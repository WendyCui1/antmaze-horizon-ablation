import numpy as np


def condition_observations(observations, goal):
    goals = np.broadcast_to(np.asarray(goal, dtype=observations.dtype), observations.shape)
    return np.concatenate((observations, goals), axis=-1)


def sample_tasks(samplers, goals, batch_size):
    assignments = np.random.randint(len(samplers), size=batch_size)
    batches, positions = [], []
    for task, (sample, goal) in enumerate(zip(samplers, goals, strict=True)):
        indices = np.flatnonzero(assignments == task)
        if indices.size == 0:
            continue
        batch = sample(indices.size)
        for field in ('observations', 'full_observations', 'next_observations'):
            if field in batch:
                batch[field] = condition_observations(batch[field], goal)
        batches.append(batch)
        positions.append(indices)
    original_order = np.argsort(np.concatenate(positions))
    return {key: np.concatenate([batch[key] for batch in batches])[original_order] for key in batches[0]}
