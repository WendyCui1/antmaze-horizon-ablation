import unittest
import numpy as np
from horizon import GAMMA, TRAIN_STEPS, pac_target, block_target, jobs


class HorizonTest(unittest.TestCase):
    def test_million_update_schedule(self):
        from run import checkpoints

        for name in jobs('all'):
            with self.subTest(name=name):
                expected = list(range(100_000, 1_000_001, 100_000))
                if name.startswith('lac'):
                    expected = sorted(expected + [250_000, 350_000])
                self.assertEqual(checkpoints(name, False), expected)
                self.assertEqual(checkpoints(name, True), [1, 2])

    def test_locked_variants(self):
        self.assertEqual(jobs('all'), ['pac201', 'pac51', 'lac4', 'lac64'])
        self.assertEqual(jobs('3'), ['lac4', 'lac64'])

    def test_pac_pre_action_goals(self):
        # Current, first future, last reward slot, bootstrap state, unrelated goal.
        starts = np.zeros(5, dtype=int)
        end, reward, mask, disc = pac_target(starts, np.array([0, 1, 3, 4, 11]), np.full(5, 7))
        full = 1 + GAMMA + GAMMA**2 + GAMMA**3
        np.testing.assert_allclose(reward, [0, -1, -1-GAMMA-GAMMA**2, -full, -full])
        np.testing.assert_array_equal(mask, [0, 0, 0, 1, 1])
        np.testing.assert_allclose(disc * mask, [0, 0, 0, GAMMA**4, GAMMA**4])
        np.testing.assert_array_equal(end, [4]*5)

    def test_never_cross_episode(self):
        end, reward, mask, disc = pac_target(np.array([4, 5]), np.array([7, 8]), np.array([6, 6]))
        np.testing.assert_array_equal(end, [6, 6])
        np.testing.assert_allclose(reward, [-1-GAMMA, -1])
        np.testing.assert_allclose(disc * mask, [GAMMA**2, GAMMA])

    def test_block_discount(self):
        rewards, continuation = block_target(np.array([1., 0., 0.]))
        np.testing.assert_allclose(rewards, [-1, 0, 0])
        np.testing.assert_allclose(continuation, [GAMMA, 0, 0])
        self.assertAlmostEqual(float(rewards[0] + continuation[0] * -100), -100.5)

    def test_same_goals_and_actions_as_one_step(self):
        from train_antmaze import make_config
        from third_party.trl.utils.datasets import Dataset, GCDataset
        from horizon import PacSampler

        _, cfg = make_config('pac', TRAIN_STEPS, None, False)
        self.assertEqual(cfg.train_steps, 1_000_000)
        x = np.arange(14, dtype=np.float32)[:, None]
        data = Dataset.create(observations=x, actions=x/20,
                              valids=np.tile([1]*6+[0],2),
                              terminals=np.tile([0]*5+[1,1],2))
        dataset = GCDataset(data, cfg)
        np.random.seed(0)
        old = dataset.sample(256)
        np.random.seed(0)
        new = PacSampler(dataset)(256)
        for key in ('observations','actions','actor_goals','value_goals'):
            np.testing.assert_array_equal(old[key], new[key])
        for i in range(256):
            t, g, end = [int(new[k][i,0]) for k in ('observations','value_goals','next_observations')]
            self.assertEqual(end, min(t+4, t//7*7+6))
            ret, mask = 0., 1.
            for j in range(t, end):
                if j == g:
                    mask = 0.
                    break
                ret -= GAMMA**(j-t)
            self.assertAlmostEqual(new['rewards'][i], ret)
            self.assertEqual(new['masks'][i], mask)
            self.assertAlmostEqual(new['td_discount'][i], GAMMA**(end-t))

    def test_lac_projected_mean_and_terminal(self):
        from types import SimpleNamespace
        import jax.numpy as jnp
        from lac.agent import LACAgent

        spec = SimpleNamespace(config=dict(num_atoms=51, v_min=-200., v_max=0.))
        probs = jnp.zeros((2, 51)).at[:, 25].set(1.)
        reward, disc = block_target(jnp.array([1.,0.]))
        target = LACAgent.categorical_projection(spec, probs, reward, disc)
        np.testing.assert_allclose(target.sum(axis=-1), 1.)
        np.testing.assert_allclose(target @ jnp.linspace(-200., 0., 51), [-100.5, 0.], atol=1e-5)
