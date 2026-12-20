import unittest
from dataclasses import replace

import numpy as np

from proto.descriptors.generator import Relation, generate
from proto.execution.contract import check_mapping
from proto.execution.kv import execute, plan_kv


def relation(q, rows, op="sum"):
    idx = np.array(rows, dtype=np.int32)
    r = Relation(q + 10, q, idx, idx * 4)
    r.reducer["op"] = op
    return r


class KVTest(unittest.TestCase):
    def setUp(self):
        self.kv = np.arange(1024, dtype=np.int32)[:, None]
        self.kv.flags.writeable = False
        self.rels = [relation(0, [1, 3]), relation(1, [0, 2])]

    def test_shared_mapping(self):
        plan = plan_kv(self.rels[::-1], self.kv, "shared")
        out, _ = execute(plan, self.kv)
        self.assertEqual([out[0].item(), out[1].item()], [4, 2])
        self.assertEqual(plan.groups[0].rows.tolist(), [0, 1, 2, 3])
        rels = [self.rels[0], relation(1, [3, 5], "max")]
        plan = plan_kv(rels, self.kv, "shared")
        rels[0].topk_indices[0] = 0  # Plan owns the snapshot.
        out, stats = execute(plan, self.kv)
        self.assertEqual((stats.gather_rows, stats.gather_calls), (3, 1))
        self.assertEqual([out[0].item(), out[1].item()], [4, 5])

    def test_semantic_changes(self):
        for idx, op, expected in [([1, 3], "sum", 4), ([65, 67], "sum", 132), ([1, 3], "max", 3)]:
            plan = plan_kv([relation(2, idx, op)], self.kv, "direct")
            self.assertEqual(plan.groups[0].rows.tolist(), idx)
            self.assertEqual(plan.groups[0].members[0].op, op)
            self.assertEqual(execute(plan, self.kv)[0][2].item(), expected)

    def test_boundary_and_order(self):
        for n in [1, 63, 255, 256, 257, 513]:
            rels = generate(4, n, 1024, kv_stride_bytes=4)
            for i, r in enumerate(rels):
                r.reducer.update(op=("max" if i % 2 else "sum"), associative=i != 0, commutative=i < 2)
            for strategy in ("direct", "tiled", "shared", "auto"):
                plan = plan_kv(rels, self.kv, strategy)
                outputs, stats = execute(plan, self.kv)
                for r in rels:
                    expected = getattr(self.kv[r.topk_indices], r.reducer["op"])(axis=0)
                    np.testing.assert_array_equal(outputs[r.query_id], expected)
                if strategy == "tiled" and n > 256:
                    self.assertGreater(stats.gather_calls, len(rels))
                    self.assertEqual(len(plan.groups[0].members[0].spans), 1)

    def test_auto(self):
        self.assertEqual(plan_kv(self.rels, self.kv).reason, "small")
        self.assertEqual(plan_kv(self.rels, self.kv, min_rows=0).reason, "low_overlap")
        same = [relation(q, range(256)) for q in range(2)]
        self.assertEqual(plan_kv(same, self.kv).strategy, "shared")
        self.assertEqual(plan_kv(same, self.kv, shared_budget=1024).reason, "budget")

    def test_float_sum_retains_original_reduction(self):
        kv = np.random.default_rng(9).normal(size=(1024, 1)).astype(np.float32)
        kv.flags.writeable = False
        rels = [relation(0, range(513)), relation(1, range(49, 562))]
        self.assertEqual(plan_kv(rels, kv, "tiled").reason, "preserve_reduction")
        for mode in ("direct", "tiled", "shared", "auto"):
            out, _ = execute(plan_kv(rels, kv, mode), kv)
            for r in rels:
                np.testing.assert_array_equal(out[r.query_id], kv[r.topk_indices].sum(axis=0))

    def test_bad_descriptors(self):
        r = self.rels[0]
        for invalid in [replace(r, kv_offsets=r.kv_offsets + 4), relation(0, [1024]),
                        relation(0, [1, 1]), relation(0, [-1]), relation(0, [1], "min")]:
            with self.assertRaises(ValueError):
                plan_kv([invalid], self.kv)
        with self.assertRaises(ValueError):
            plan_kv([r, replace(r, relation_id=50)], self.kv)
        with self.assertRaises(ValueError):
            plan_kv(self.rels, self.kv.copy())

    def test_bad_plans_even_with_constant_values(self):
        kv = np.zeros_like(self.kv)
        kv.flags.writeable = False
        plan = plan_kv(self.rels, kv, "shared")
        g, = plan.groups
        m, other = g.members
        for members in [(m,), (m, m), (replace(m, inverse=m.inverse[::-1]), other),
                        (replace(m, spans=((0, 1), (0, 1))), other),
                        (replace(m, spans=((0, 1),)), other), (replace(m, query_id=1), other)]:
            with self.assertRaises(ValueError):
                check_mapping(replace(plan, groups=(replace(g, members=members),)), self.rels)
