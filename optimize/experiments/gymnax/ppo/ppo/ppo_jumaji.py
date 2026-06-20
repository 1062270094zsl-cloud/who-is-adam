import os

# disable randomness
os.environ["XLA_FLAGS"] = "--xla_gpu_deterministic_ops=true"

import jax
import jax.numpy as jnp
import hydra
from flax.training.train_state import TrainState
from typing import NamedTuple, Any
from jax._src.typing import Array
from omegaconf import OmegaConf
import datetime
from optimize.utils.wandb_multilogger import WandbMultiLogger
from optimize.networks.mlp import ActorCriticDiscreteJumanji
import numpy as np
import optax
import jumanji
from jumanji.wrappers import VmapAutoResetWrapper
from optimize.utils.jax_utils import pytree_norm


class Transition(NamedTuple):
    obs: jnp.ndarray
    action: jnp.ndarray
    log_prob: jnp.ndarray
    reward: jnp.ndarray
    done: jnp.ndarray
    new_done: jnp.ndarray
    value: jnp.ndarray
    info: Any


class RunnerState(NamedTuple):
    train_state: TrainState
    running_grad: Any
    env_state: Any
    obs: jnp.ndarray
    done: jnp.ndarray
    cumulative_return: jnp.ndarray
    timesteps: jnp.ndarray
    update_step: int
    rng: Array


class UpdateState(NamedTuple):
    train_state: TrainState
    running_grad: Any
    traj_batch: Transition
    advantages: jnp.ndarray
    targets: jnp.ndarray
    rng: Array


def flatten_obs(obs_tree):
    """把 Jumanji observation pytree flatten 成 [batch, feat]"""
    leaves = jax.tree.leaves(obs_tree)
    flat_leaves = []
    batch_size = None

    for x in leaves:
        x = jnp.asarray(x)
        if x.ndim == 0:
            # 标量观测扩成 [batch, 1] 不太适合，这里一般不会出现 batched scalar root
            x = x[None]
        if batch_size is None:
            batch_size = x.shape[0]
        flat_leaves.append(x.reshape(x.shape[0], -1).astype(jnp.float32))

    return jnp.concatenate(flat_leaves, axis=-1)


def extract_action_mask(obs_tree):
    """Maze / 2048 / CVRP 等很多 Jumanji 环境 observation 里都有 action_mask"""
    if hasattr(obs_tree, "action_mask"):
        return obs_tree.action_mask
    return None


def make_train(config):
    # Jumanji env
    env = jumanji.make(config["env_name"])

    # 并行 + 自动 reset
    env = VmapAutoResetWrapper(env)

    # config
    config["num_updates"] = (
        config["total_timesteps"] // config["num_steps"] // config["num_envs"]
    )
    config["minibatch_size"] = (
        config["num_envs"] * config["num_steps"] // config["num_minibatches"]
    )

    def train(rng, exp_id):
        def train_setup(rng):
            # batched reset: VmapAutoResetWrapper.reset 需要 [num_envs, 2] keys
            rng, _rng_reset = jax.random.split(rng)
            reset_keys = jax.random.split(_rng_reset, config["num_envs"])
            env_state, timestep = env.reset(reset_keys)

            obs = flatten_obs(timestep.observation)

            def linear_schedule(count):
                frac = (
                    1.0
                    - (count // (config["num_minibatches"] * config["update_epochs"]))
                    / config["num_updates"]
                )
                return config["lr"] * frac

            if config["anneal_lr"]:
                lr_schedule = linear_schedule
            else:
                lr_schedule = config["lr"]

            # 用 flatten 后的 obs 维度初始化网络
            network = ActorCriticDiscreteJumanji(
                action_dim=int(env.action_spec.num_values),
                activation=config["activation"],
            )

            rng, _rng = jax.random.split(rng)
            init_x = jnp.zeros_like(obs)
            network_params = network.init(_rng, init_x)

            if config["optimizer"] == "adam":
                tx = optax.chain(
                    optax.clip_by_global_norm(config["max_grad_norm"]),
                    optax.adam(
                        learning_rate=lr_schedule,
                        eps=config["eps"],
                        b1=config["beta_1"],
                        b2=config["beta_2"],
                    ),
                )
            elif config["optimizer"] == "rmsprop":
                tx = optax.chain(
                    optax.clip_by_global_norm(config["max_grad_norm"]),
                    optax.rmsprop(learning_rate=lr_schedule, eps=1e-5),
                )
            elif config["optimizer"] == "sgd":
                tx = optax.chain(
                    optax.clip_by_global_norm(config["max_grad_norm"]),
                    optax.sgd(learning_rate=lr_schedule),
                )
            elif config["optimizer"] == "yogi":
                tx = optax.chain(
                    optax.clip_by_global_norm(config["max_grad_norm"]),
                    optax.yogi(
                        learning_rate=lr_schedule,
                        eps=1e-8,
                        b1=config["beta_1"],
                        b2=config["beta_2"],
                    ),
                )
            elif config["optimizer"] == "myyogi":
                tx = optax.chain(
                    optax.clip_by_global_norm(config["max_grad_norm"]),
                    optax.myyogi(
                        learning_rate=lr_schedule,
                        eps=1e-8,
                        b1=config["beta_1"],
                        b2=config["beta_2"],
                    ),
                )
            elif config["optimizer"] == "ano":
                tx = optax.chain(
                    optax.clip_by_global_norm(config["max_grad_norm"]),
                    optax.ano(
                        learning_rate=lr_schedule,
                        eps=config["eps"],
                        b1=config["beta_1"],
                        b2=config["beta_2"],
                    ),
                )
            elif config["optimizer"] == "myano":
                tx = optax.chain(
                    optax.clip_by_global_norm(config["max_grad_norm"]),
                    optax.myano(
                        learning_rate=lr_schedule,
                        eps=config["eps"],
                        b1=config["beta_1"],
                        b2=config["beta_2"],
                    ),
                )
            else:
                raise ValueError(f"Unknown optimizer: {config['optimizer']}")

            train_state = TrainState.create(
                apply_fn=network.apply,
                params=network_params,
                tx=tx,
            )

            running_grad = jax.tree.map(jnp.zeros_like, network_params)
            return env_state, obs, train_state, running_grad, network

        rng, _rng_setup = jax.random.split(rng)
        env_state, obs, train_state, running_grad, network = train_setup(_rng_setup)

        def _train_loop(runner_state, unused):
            initial_timesteps = runner_state.timesteps

            def _env_step(runner_state, unused):
                train_state = runner_state.train_state
                env_state = runner_state.env_state
                obs = runner_state.obs
                done = runner_state.done
                rng = runner_state.rng

                # policy forward
                pi, value = network.apply(train_state.params, obs)

                # 如果 observation 里有 action_mask，可以把非法动作 mask 掉
                # 但你现在的 ActorCriticDiscrete 可能不支持 masked categorical
                # 所以这里先不强行加；Maze 中非法动作通常会 no-op，但训练效果可能变差
                rng, _rng_action = jax.random.split(rng)
                action = pi.sample(seed=_rng_action)
                log_prob = pi.log_prob(action)

                # Jumanji step
                env_state, timestep = env.step(env_state, action)

                new_obs_raw = timestep.observation
                new_obs = flatten_obs(new_obs_raw)
                reward = timestep.reward

                # StepType: FIRST=0, MID=1, LAST=2
                new_done = timestep.step_type == 2

                timesteps = runner_state.timesteps + 1
                timesteps = jnp.where(new_done, 0, timesteps)

                transition = Transition(
                    obs=obs,
                    action=action,
                    log_prob=log_prob,
                    reward=reward,
                    done=done,
                    new_done=new_done,
                    value=value.squeeze(-1) if value.ndim > 1 else value.squeeze(),
                    info=timestep.extras,
                )

                runner_state = RunnerState(
                    train_state=train_state,
                    running_grad=runner_state.running_grad,
                    env_state=env_state,
                    obs=new_obs,
                    done=new_done,
                    cumulative_return=runner_state.cumulative_return,
                    timesteps=timesteps,
                    update_step=runner_state.update_step,
                    rng=rng,
                )

                return runner_state, transition

            runner_state, traj_batch = jax.lax.scan(
                _env_step,
                runner_state,
                None,
                config["num_steps"],
            )

            train_state = runner_state.train_state
            last_obs = runner_state.obs
            rng = runner_state.rng

            _, last_value = network.apply(train_state.params, last_obs)

            def _calculate_gae(traj_batch, last_val):
                def _get_advantages(gae_and_next_value, transition):
                    gae, next_value = gae_and_next_value
                    done, value, reward = (
                        transition.new_done,
                        transition.value,
                        transition.reward,
                    )
                    delta = reward + config["gamma"] * next_value * (1 - done) - value
                    gae = (
                        delta
                        + config["gamma"] * config["gae_lambda"] * (1 - done) * gae
                    )
                    return (gae, value), gae

                _, advantages = jax.lax.scan(
                    _get_advantages,
                    (jnp.zeros_like(last_val), last_val),
                    traj_batch,
                    reverse=True,
                    unroll=16,
                )
                return advantages, advantages + traj_batch.value

            advantages, targets = _calculate_gae(traj_batch, last_value)

            def _update_epoch(update_state, unused):
                train_state = update_state.train_state
                running_grad = update_state.running_grad
                traj_batch = update_state.traj_batch
                advantages = update_state.advantages
                targets = update_state.targets
                rng = update_state.rng

                rng, _rng_permute = jax.random.split(rng)
                permutation = jax.random.permutation(_rng_permute, config["num_envs"])

                batch = (traj_batch, advantages, targets)
                shuffled_batch = jax.tree.map(
                    lambda x: jnp.take(x, permutation, axis=1), batch
                )
                shuffled_batch_split = jax.tree.map(
                    lambda x: jnp.reshape(
                        x,
                        [x.shape[0], config["num_minibatches"], -1] + list(x.shape[2:]),
                    ),
                    shuffled_batch,
                )
                minibatches = jax.tree.map(
                    lambda x: jnp.swapaxes(x, 0, 1),
                    shuffled_batch_split,
                )

                def _update_minibatch(carry, minibatch):
                    train_state, running_grad = carry
                    traj_minibatch, advantages_minibatch, targets_minibatch = minibatch

                    def _loss(params, traj_minibatch, gae_minibatch, targets_minibatch):
                        pi, value = network.apply(params, traj_minibatch.obs)
                        log_prob = pi.log_prob(traj_minibatch.action)

                        logratio = log_prob - traj_minibatch.log_prob
                        ratio = jnp.exp(logratio)

                        gae_minibatch = (gae_minibatch - gae_minibatch.mean()) / (
                            gae_minibatch.std() + 1e-8
                        )

                        loss_actor_1 = ratio * gae_minibatch
                        loss_actor_2 = (
                            jnp.clip(
                                ratio,
                                1.0 - config["clip_eps"],
                                1.0 + config["clip_eps"],
                            )
                            * gae_minibatch
                        )
                        loss_actor = -jnp.minimum(loss_actor_1, loss_actor_2).mean()
                        entropy = pi.entropy().mean()

                        value_pred_clipped = traj_minibatch.value + (
                            value - traj_minibatch.value
                        ).clip(-config["clip_eps"], config["clip_eps"])

                        value_loss = jnp.square(value - targets_minibatch)
                        value_loss_clipped = jnp.square(
                            value_pred_clipped - targets_minibatch
                        )
                        value_loss = 0.5 * jnp.maximum(value_loss, value_loss_clipped).mean()

                        approx_kl_backward = ((ratio - 1) - logratio).mean()
                        approx_kl_forward = (ratio * logratio - (ratio - 1)).mean()
                        clip_frac = jnp.mean(jnp.abs(ratio - 1) > config["clip_eps"])

                        total_loss = (
                            loss_actor
                            + config["vf_coef"] * value_loss
                            - config["ent_coef"] * entropy
                        )

                        return total_loss, {
                            "value_loss": value_loss,
                            "actor_loss": loss_actor,
                            "entropy": entropy,
                            "ratio": ratio,
                            "approx_kl_backward": approx_kl_backward,
                            "approx_kl_forward": approx_kl_forward,
                            "clip_frac": clip_frac,
                            "gae_mean": gae_minibatch.mean(),
                            "gae_std": gae_minibatch.std(),
                            "gae_max": gae_minibatch.max(),
                        }

                    grad_fn = jax.value_and_grad(_loss, has_aux=True)
                    total_loss, grads = grad_fn(
                        train_state.params,
                        traj_minibatch,
                        advantages_minibatch,
                        targets_minibatch,
                    )

                    updated_train_state = train_state.apply_gradients(grads=grads)

                    def cosine_similarity(grad1, grad2):
                        flat_grad1 = jax.tree.leaves(grad1)
                        flat_grad2 = jax.tree.leaves(grad2)
                        vec1 = jnp.concatenate([jnp.ravel(x) for x in flat_grad1])
                        vec2 = jnp.concatenate([jnp.ravel(x) for x in flat_grad2])
                        dot_product = jnp.dot(vec1, vec2)
                        norm1 = jnp.linalg.norm(vec1)
                        norm2 = jnp.linalg.norm(vec2)
                        denominator = norm1 * norm2
                        return jnp.where(denominator > 1e-8, dot_product / denominator, 0.0)

                    cos_sim = cosine_similarity(grads, running_grad)

                    # 注意：这里只有你的 opt_state 结构和 optax.chain 的层级匹配时才安全
                    try:
                        mu_prev = train_state.opt_state[1][0].mu
                        mu_now = updated_train_state.opt_state[1][0].mu
                        nu_now = updated_train_state.opt_state[1][0].nu

                        cos_sim_mu = cosine_similarity(grads, mu_now)
                        mu_norm = pytree_norm(mu_now)
                        nu_norm = pytree_norm(nu_now)
                    except Exception:
                        cos_sim_mu = 0.0
                        mu_norm = 0.0
                        nu_norm = 0.0

                    cos_sim_clamped = jnp.clip(cos_sim, -1.0, 1.0)
                    gradient_angle_rad = jnp.arccos(cos_sim_clamped)
                    gradient_angle_deg = gradient_angle_rad * 180.0 / jnp.pi

                    new_running_grad = grads

                    total_loss[1]["grad_norm"] = pytree_norm(grads)
                    total_loss[1]["mu_norm"] = mu_norm
                    total_loss[1]["nu_norm"] = nu_norm
                    total_loss[1]["cosine_similarity"] = cos_sim
                    total_loss[1]["gradient_angle_deg"] = gradient_angle_deg
                    total_loss[1]["cosine_similarity_mu"] = cos_sim_mu

                    return (updated_train_state, new_running_grad), total_loss

                (final_train_state, final_running_grad), total_loss = jax.lax.scan(
                    _update_minibatch,
                    (train_state, running_grad),
                    minibatches,
                )

                update_state = UpdateState(
                    train_state=final_train_state,
                    running_grad=final_running_grad,
                    traj_batch=traj_batch,
                    advantages=advantages,
                    targets=targets,
                    rng=rng,
                )

                return update_state, total_loss

            update_state = UpdateState(
                train_state=train_state,
                running_grad=runner_state.running_grad,
                traj_batch=traj_batch,
                advantages=advantages,
                targets=targets,
                rng=rng,
            )

            update_state, loss_info = jax.lax.scan(
                _update_epoch,
                update_state,
                None,
                config["update_epochs"],
            )

            # return logging
            reward = traj_batch.reward
            done = traj_batch.new_done
            cumulative_return = runner_state.cumulative_return

            def _returns(carry_return, inputs):
                reward, done = inputs
                cumulative_return = carry_return + reward
                reset_return = jnp.zeros_like(reward)
                carry_return = jnp.where(done, reset_return, cumulative_return)
                return carry_return, cumulative_return

            new_cumulative_return, returns = jax.lax.scan(
                _returns,
                cumulative_return,
                (reward, done),
            )

            only_returns = jnp.where(done, returns, 0.0)
            returns_avg = jnp.where(done.sum() > 0, only_returns.sum() / done.sum(), 0.0)

            def _episode_lengths(carry_length, done):
                cumulative_length = carry_length + 1
                reset_length = jnp.zeros(done.shape, dtype=jnp.int32)
                carry_length = jnp.where(done, reset_length, cumulative_length)
                return carry_length, cumulative_length

            _, episode_lengths = jax.lax.scan(_episode_lengths, initial_timesteps, done)
            only_episode_ends = jnp.where(done, episode_lengths, 0)
            episode_length_avg = jnp.where(
                done.sum() > 0, only_episode_ends.sum() / done.sum(), 0.0
            )

            # network stats
            network_leaves = jax.tree.leaves(update_state.train_state.params)
            flat_network = jnp.concatenate([jnp.ravel(x) for x in network_leaves])
            network_l1 = jnp.sum(jnp.abs(flat_network))
            network_l2 = jnp.linalg.norm(flat_network)
            network_linfty = jnp.max(jnp.abs(flat_network))
            network_mu = jnp.mean(flat_network)
            network_std = jnp.std(flat_network)
            network_max = jnp.max(flat_network)
            network_min = jnp.min(flat_network)

            total_loss, loss_info = loss_info
            loss_info["total_loss"] = total_loss
            loss_info = jax.tree.map(lambda x: x.mean(), loss_info)

            metric = {}
            metric["update_step"] = runner_state.update_step
            metric["env_step"] = (
                runner_state.update_step * config["num_envs"] * config["num_steps"]
            )
            metric["return"] = returns_avg
            metric["episode_length"] = episode_length_avg
            metric["network_l1"] = network_l1
            metric["network_l2"] = network_l2
            metric["network_linfty"] = network_linfty
            metric["network_mu"] = network_mu
            metric["network_std"] = network_std
            metric["network_max"] = network_max
            metric["network_min"] = network_min
            metric.update(loss_info)

            def callback(exp_id, metric):
                np_log_dict = {k: np.array(v) for k, v in metric.items()}
                LOGGER.log(int(exp_id), np_log_dict)

            jax.experimental.io_callback(callback, None, exp_id, metric)

            runner_state = RunnerState(
                train_state=update_state.train_state,
                running_grad=update_state.running_grad,
                env_state=runner_state.env_state,
                obs=runner_state.obs,
                done=runner_state.done,
                cumulative_return=new_cumulative_return,
                timesteps=runner_state.timesteps,
                update_step=runner_state.update_step + 1,
                rng=runner_state.rng,
            )

            return runner_state, metric

        rng, _train_rng = jax.random.split(rng)
        done = jnp.zeros((config["num_envs"],), dtype=jnp.bool_)
        cumulative_return = jnp.zeros((config["num_envs"],), dtype=jnp.float32)

        initial_runner_state = RunnerState(
            train_state=train_state,
            running_grad=running_grad,
            env_state=env_state,
            obs=obs,
            done=done,
            cumulative_return=cumulative_return,
            timesteps=jnp.zeros((config["num_envs"],), dtype=jnp.int32),
            update_step=0,
            rng=_train_rng,
        )

        final_runner_state, metrics_batch = jax.lax.scan(
            _train_loop,
            initial_runner_state,
            None,
            length=config["num_updates"],
        )
        return final_runner_state, metrics_batch

    return train


@hydra.main(version_base=None, config_path="./", config_name="config_jumaji")
def main(config):
    global LOGGER
    LOGGER = None
    try:
        config = OmegaConf.to_container(config)
        rng = jax.random.PRNGKey(config["seed"])
        rng_seeds = jax.random.split(rng, config["num_seeds"])
        exp_ids = jnp.arange(config["num_seeds"])

        print("Starting compile...")
        train_vmap = jax.vmap(make_train(config))
        train_vjit = jax.jit(train_vmap)
        print("Compile finished...")

        job_type = f"{config['job_type']}_{config['env_name']}"
        group = (
            f"ppo_beta1_{config['beta_1']}_ppo_beta2_{config['beta_2']}_{config['env_name']}_{config['optimizer']}"
            + datetime.datetime.now().strftime("_%Y-%m-%d_%H-%M-%S")
        )

        LOGGER = WandbMultiLogger(
            project=config["project"],
            group=group,
            job_type=job_type,
            config=config,
            mode=config["wandb_mode"],
            seed=config["seed"],
            num_seeds=config["num_seeds"],
        )

        print("Running...")
        out = jax.block_until_ready(train_vjit(rng_seeds, exp_ids))

    finally:
        if LOGGER is not None:
            LOGGER.finish()
        print("Finished.")


if __name__ == "__main__":
    main()