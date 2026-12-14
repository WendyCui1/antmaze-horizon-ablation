"""Paired AntMaze Giant ablations. Launch with python run.py."""
import csv
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
import random

import jax
import numpy as np
import ogbench
import gymnasium as gym
from flax import serialization
from tqdm import trange

from horizon import GAMMA, SEED, TASK, TRAIN_STEPS, PacSampler
from train_antmaze import make_config, reset_goal_episode


def build_pac(path, variant, smoke):
    from third_party.trl.utils.datasets import Dataset, GCDataset

    cls, cfg = make_config('pac', TRAIN_STEPS, None, smoke)
    assert cfg.discount == GAMMA
    cfg.num_atoms = int(variant[3:])
    data = ogbench.load_dataset(path, compact_dataset=True)
    data['actions'] = data['actions'].clip(-1 + 1e-5, 1 - 1e-5)
    sampler = PacSampler(GCDataset(Dataset.create(**data), cfg))
    agent = cls.create(SEED, sampler(1), cfg)
    return agent, cfg, sampler, []


def build_lac(path, variant, smoke, stack):
    from lac.agent import LACAgent, get_config
    from lac.datasets import Dataset
    from lac.towers import ScaleLACActor, ScaleLACCritic
    from lac.tasks import condition_observations, sample_tasks
    from ogbench.relabel_utils import relabel_dataset

    depth = int(variant[3:])
    cfg = get_config()
    cfg.update(dict(critic_num_layers=depth, horizon_length=4, discount=GAMMA,
                    lmbda=10., v_min=-1/(1-GAMMA), num_atoms=51))
    if smoke:
        cfg.batch_size = 8
    data = ogbench.load_dataset(path, compact_dataset=False, add_info=True)
    qpos = data.pop('qpos')
    data.pop('qvel', None)
    fixed, samplers, goals = [], [], []
    for task in range(1, 6):
        name = f'antmaze-giant-singletask-task{task}-v0'
        env = gym.make(name)
        stack.callback(env.close)
        labels = dict(qpos=qpos)
        relabel_dataset(name, env, labels)
        dataset = Dataset.create(**data, rewards=labels['rewards'], masks=labels['masks'])
        samplers.append(partial(dataset.sample_sequence, sequence_length=4, discount=GAMMA))
        env.action_space.seed(SEED + task)
        _, info = env.reset(seed=SEED + task)
        goals.append(info['goal'].astype(np.float32))
        fixed.append((env, goals[-1]))
    np.random.seed(SEED)
    obs = condition_observations(data['observations'][0], goals[0])
    action = data['actions'][0]
    actor = ScaleLACActor(action.size, depth)
    critic = ScaleLACCritic(depth, cfg.num_atoms)
    agent = LACAgent.create(SEED, obs, action, cfg, actor_def=actor, critic_def=critic)
    return agent, cfg, partial(sample_tasks, samplers, goals), fixed


def rollout(agent, pac, env, task, episode, fixed_goal, smoke):
    if fixed_goal is None:
        seed = int(np.random.SeedSequence([SEED, task, episode]).generate_state(1)[0])
        obs, info = reset_goal_episode(env, task, seed)
        goal = info['goal']
    else:
        seed = SEED + 1000 * task + episode
        np.random.seed(seed)
        env.action_space.seed(seed)
        obs, _ = env.reset(seed=seed)
        goal = fixed_goal
    rng = jax.random.PRNGKey(seed)
    success = False
    length = 0
    while True:
        inputs = np.concatenate((obs, goal)).astype(np.float32)
        if pac:
            rng, key = jax.random.split(rng)
            action = agent.sample_actions(inputs, seed=key)
        else:
            action = agent.sample_actions(inputs)
        action = np.asarray(action)
        if not np.isfinite(action).all():
            raise FloatingPointError('Nonfinite action')
        obs, _, terminated, truncated, info = env.step(action.clip(-1, 1))
        success |= bool(info['success'])
        length += 1
        if terminated or truncated or (smoke and length == 3):
            return seed, int(success), length


def evaluate(agent, pac, env, fixed, smoke, step, writer, episodes):
    state = np.random.get_state()
    try:
        for protocol, tasks, count in [('standard', [(env, None)] * 5, episodes),
                                       ('fixed', fixed, 50)]:
            if not tasks:
                continue
            count = 1 if smoke else count
            hits = 0
            for task, (sim, goal) in enumerate(tasks, 1):
                for ep in range(count):
                    seed, hit, length = rollout(agent, pac, sim, task, ep, goal, smoke)
                    writer.writerow([step, protocol, task, ep, seed, hit, length])
                    hits += hit
            print(f'{step} {protocol}: {hits}/{5 * count}', flush=True)
    finally:
        np.random.set_state(state)


def train(variant, output, path, smoke, devices, episodes, steps):
    from lac.parallel import DataParallelCRL
    pac = variant.startswith('pac')
    visible = jax.local_devices()
    if not 1 <= devices <= len(visible):
        raise ValueError(f'Requested {devices} devices, found {visible}')
    np.random.seed(SEED)
    random.seed(SEED)
    with ExitStack() as stack:
        env = gym.make('antmaze-giant-v0')
        stack.callback(env.close)
        if len(env.unwrapped.task_infos) != 5:
            raise ValueError('Expected five evaluation tasks')
        if pac:
            agent, cfg, sample, fixed = build_pac(path, variant, smoke)
        else:
            np.random.seed(SEED)
            agent, cfg, sample, fixed = build_lac(path, variant, smoke, stack)
        parallel = DataParallelCRL(visible[:devices], cfg.batch_size) if devices > 1 else None
        if parallel:
            agent = parallel.place_agent(agent)
        update = parallel.update if parallel else type(agent).update
        meta = dict(variant=variant, seed=SEED, task=TASK, path=str(path), smoke=smoke,
                    devices=[str(x) for x in visible[:devices]], steps=steps, horizon=4,
                    standard_episodes=1 if smoke else episodes, fixed_episodes=(1 if smoke else 50) if fixed else 0,
                    target='discounted_4step' if pac else 'one_cost_one_discount_per_block',
                    goal_sampling='trajectory_relabel' if pac else 'five_fixed',
                    config=cfg.to_dict())
        if fixed:
            meta.update(actor_residual_depth=int(variant[3:]), critic_residual_depth=int(variant[3:]),
                        fixed_goals=[goal.tolist() for _, goal in fixed])
        output.mkdir(parents=True, exist_ok=False)
        (output/'config.json').write_text(json.dumps(meta, indent=2)+'\n')
        stream = stack.enter_context((output/'episodes.csv').open('w', newline=''))
        logs = stack.enter_context((output/'metrics.jsonl').open('w'))
        writer = csv.writer(stream)
        writer.writerow(['step','protocol','task','episode','reset_seed','success','length'])
        for step in trange(1, steps[-1]+1, desc=variant, mininterval=5):
            agent, info = update(agent, sample(cfg.batch_size))
            if step == 1 or step % 1000 == 0 or step in steps:
                stats = {k: float(np.asarray(v).mean()) for k,v in info.items()}
                if not np.isfinite(list(stats.values())).all():
                    raise FloatingPointError(f'{step}: {stats}')
                print(json.dumps(dict(step=step, **stats)), file=logs, flush=True)
            if step in steps:
                host = jax.device_get(agent)
                tmp = output / f'{step}.tmp'
                tmp.write_bytes(serialization.to_bytes(host))
                tmp.replace(output / f'{step}.msgpack')
                evaluate(agent, pac, env, fixed, smoke, step, writer, episodes)
                stream.flush()
        (output/'DONE').write_text(f'{steps[-1]}\n')
