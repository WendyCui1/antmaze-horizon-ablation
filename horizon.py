"""Only the four requested jobs. Same task, one fixed training seed."""
import numpy as np

GAMMA = 0.995
SEED = 0
TRAIN_STEPS = 1_000_000
TASK = 'antmaze-giant-navigate-v0'
GROUPS = {'1': ['pac201'], '2': ['pac51'], '3': ['lac4', 'lac64']}


def jobs(group):
    if group == 'all':
        return sum(GROUPS.values(), [])
    return GROUPS[group] if group in GROUPS else [group]


def pac_target(starts, goals, last_observations):
    """Sum pre-action costs until success, 4 steps, or the last logged state.

    A goal at exactly t+4 belongs to the bootstrap state, just as t+1 does
    for the original one-step objective. A dataset cut is not a goal hit.
    """
    steps = np.minimum(4, last_observations - starts)
    if np.any(steps <= 0):
        raise ValueError('Sampled a start with no valid successor')
    offset = goals - starts
    hit = (offset >= 0) & (offset < steps)
    costs = np.where(hit, offset, steps)
    rewards = -np.cumsum([0., 1., GAMMA, GAMMA**2, GAMMA**3])[costs]
    return starts + steps, rewards, (~hit).astype(np.float32), GAMMA**steps


def block_target(final_mask):
    """One abstract transition. Any success in the window ends the task."""
    return -final_mask, GAMMA * final_mask


class PacSampler:
    def __init__(self, dataset):
        self.dataset = dataset
        # Compact OGBench marks both the last transition and its successor
        # terminal. Only the latter has valids=0 and is the last observation.
        self.ends = np.flatnonzero(dataset.dataset['valids'] == 0)

    def __call__(self, size):
        data = self.dataset.dataset
        starts = data.get_random_idxs(size)
        batch, goals = self.dataset.sample(size, idxs=starts, return_goal_indices=True)
        ends = self.ends[np.searchsorted(self.ends, starts)]
        nxt, rewards, masks, discounts = pac_target(starts, goals, ends)
        batch.update(next_observations=data['observations'][nxt], rewards=rewards,
                     masks=masks, td_discount=discounts)
        return batch
