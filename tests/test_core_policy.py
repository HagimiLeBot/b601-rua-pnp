"""No devices, pretrained models, tokens, or network access are needed."""

import unittest
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

if np is not None:
    from b601_gpt_pnp.transfer import TransferGate
    from examples.replay_gate import RUNS, replay_gate

try:
    import cv2
except ModuleNotFoundError:
    cv2 = None

if cv2 is not None and np is not None:
    from b601_gpt_pnp.policy import GuidedPolicy
    from b601_gpt_pnp.vision import DynamicTarget, observed_order
    from examples.replay import load_request, replay


@unittest.skipIf(np is None, "Install NumPy to replay gate traces")
class GateTests(unittest.TestCase):
    def test_all_four_hardware_traces(self):
        self.assertEqual(tuple(RUNS), (("act", "C02"), ("act", "C04"), ("smol", "C06"), ("smol", "C08")))
        actual = [replay_gate(*key) for key in RUNS]
        self.assertEqual((actual[1]["held"], actual[1]["opening"]), (242, 295))
        self.assertEqual([x["clear_stop"] for x in actual], [355, 356, 529, 318])
        self.assertEqual([x["cancelled"] for x in actual], [45, 44, 21, 32])
        self.assertEqual([x["held_color"] for x in actual], ["orange", "blue", "blue", "blue"])

    def test_invalid_input_is_irreversible(self):
        gate = TransferGate("blue")
        self.assertFalse(gate.update(0, [0] * 6 + [np.nan], [0, 0]))
        self.assertFalse(gate.update(1, [0] * 7, [0, 0]))
        self.assertEqual(gate.reason, "invalid_observation")

    def test_reject_frame_gap(self):
        with self.assertRaises(ValueError):
            TransferGate("orange").update(1, np.zeros(7), [0, 0])

    def test_no_latch_on_stationary_close(self):
        gate = TransferGate("blue")
        for i in range(45):
            self.assertTrue(gate.update(i, [0]*6 + [-180 if i == 0 else -80], [.89, .01]))
        self.assertIsNone(gate.held)

    def test_slip_requires_review(self):
        gate = TransferGate("blue")
        for i in range(11):
            self.assertTrue(gate.update(i, [0, -i, 0, 0, 0, 0, -180 if i == 0 else -80], [.89, .01]))
        for i in range(11, 16):
            gate.update(i, [0]*6 + [-25], [.15, .01])
        self.assertEqual(gate.reason, "lost_object_review")
        self.assertEqual(gate.stop, 15)


@unittest.skipIf(cv2 is None or np is None, "Install NumPy and OpenCV for RGB and queue tests")
class PolicyTests(unittest.TestCase):
    def test_measured_order_and_both_counterfactuals_across_eight_images(self):
        for n in range(1, 9):
            trial = f"C{n:02d}"
            batch, row, rgb = load_request(trial)
            self.assertEqual(batch, "smol")
            self.assertEqual(observed_order(rgb), row["observed_colors"])
            with patch("b601_gpt_pnp.planner.propose") as planner:
                output, report = replay(trial)
                blue, blue_report = replay(trial, pick="blue")
                orange, orange_report = replay(trial, pick="orange")
                planner.assert_not_called()
            self.assertFalse(np.array_equal(blue, orange))
            self.assertTrue(orange_report["view"]["normalized"])
            self.assertFalse(blue_report["view"]["normalized"])
            self.assertIsNone(report["act_task"])
            np.testing.assert_array_equal(output, orange if row["gpt_decision"] == "pick_orange" else blue)

    def test_loss_reacquire_and_never_recolor_after_disappearance(self):
        _, _, rgb = load_request("C06")
        rgb.flags.writeable = False
        d = DynamicTarget("orange", "blue")
        first, meta = d.apply(rgb)
        self.assertFalse(np.shares_memory(first, rgb))
        self.assertTrue(meta["normalized"])
        occluded = rgb.copy()
        occluded[275:355, 223:298] = 0
        unchanged, meta = d.apply(occluded)
        np.testing.assert_array_equal(unchanged, occluded)
        self.assertFalse(meta["hidden"])
        states = [d.apply(rgb)[1] for _ in range(3)]
        self.assertEqual([s["hidden"] for s in states], [False, False, True])
        self.assertFalse(states[-1]["normalized"])

    def test_wrong_left_color_invalidates_request(self):
        _, _, rgb = load_request("C01")
        d = DynamicTarget("orange", "blue")
        with self.assertRaises(ValueError):
            d.apply(rgb)
        with self.assertRaises(ValueError):
            d.apply(rgb)
        with self.assertRaises(ValueError):
            observed_order(np.zeros_like(rgb))

    def test_language_and_visibility_change_only_at_refill(self):
        _, _, rgb = load_request("C06")
        wrist = np.zeros_like(rgb)
        q = np.zeros(7)
        q[6] = -180
        hand = rgb.copy()
        hand[275:355, 223:298] = 0
        for name, length in (("act", 100), ("smol", 50)):
            calls = []
            def predictor(batch):
                calls.append(batch)
                return np.zeros((length, 7))
            policy = GuidedPolicy(name, "orange", "blue", predictor)
            for i in range(length + 1):
                action = policy.step(rgb if i == 0 else hand, wrist, q)
                self.assertEqual(action.shape, (7,))
            self.assertEqual(len(calls), 2)
            self.assertEqual([chunk["frame"] for chunk in policy.chunks], [0, length])
            self.assertEqual([chunk["mode"] for chunk in policy.chunks], ["guided", "raw"])
            for batch in calls:
                np.testing.assert_array_equal(batch.wrist_rgb, wrist)
                self.assertFalse(np.shares_memory(batch.state_deg, q))
            if name == "act":
                self.assertEqual([x.task for x in calls], [None, None])
            else:
                self.assertIn("blue cube", calls[0].task)
                self.assertIn("orange cube", calls[1].task)

    def test_wrong_color_stop_cancels_queue_before_next_inference(self):
        _, _, rgb = load_request("C06")
        wrist = np.zeros_like(rgb)
        wrist[112:235, 293:386] = (0, 0, 255)
        for family, size in (("act", 100), ("smol", 50)):
            policy = GuidedPolicy(family, "orange", "blue", lambda _: np.zeros((size, 7)))
            for i, opening in enumerate([180] + [80]*10 + [130]*7):
                q = np.array([0, -i, 0, 0, 0, 0, -opening])
                value = policy.step(rgb, wrist if i < 13 else np.zeros_like(wrist), q)
                self.assertEqual(value is None, i == 17)
            self.assertTrue(policy.closed)
            self.assertEqual(policy.gate.reason, "released_other")
            self.assertEqual(policy.cancelled, size - 17)
            self.assertEqual(policy.remaining, 0)
            self.assertIsNone(policy.step(rgb, wrist, q))
            self.assertEqual(len(policy.chunks), 1)

    def test_queued_frames_track_loss_without_painting_unused_views(self):
        _, _, rgb = load_request("C06")
        hidden = rgb.copy()
        hidden[275:355, 223:298] = 0
        wrist = np.zeros_like(rgb)
        q = np.zeros(7)
        calls = []

        def predict(batch):
            calls.append(batch)
            return np.zeros((50, 7))

        policy = GuidedPolicy("smol", "orange", "blue", predict)
        with patch.object(cv2, "inpaint", wraps=cv2.inpaint) as paint:
            for i in range(51):
                policy.step(hidden if i == 20 else rgb, wrist, q)
        self.assertEqual([c["frame"] for c in policy.chunks], [0, 50])
        self.assertEqual([c["reason"] for c in policy.chunks], ["stable_start", "tracked_pair"])
        self.assertIn("blue cube", calls[0].task)
        self.assertIn("orange cube", calls[1].task)
        self.assertEqual(paint.call_count, 2)

    def test_observation_only_background_loss_restarts_confirmation(self):
        _, _, rgb = load_request("C06")
        view = DynamicTarget("orange", "blue")
        view.apply(rgb)
        view.observe(np.zeros_like(rgb))
        for _ in range(3):
            view.observe(rgb)
        # Leave both cubes visible but remove the low-saturation mat samples.
        tinted = rgb.copy()
        tinted[cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1] < 82] = (10, 180, 10)
        view.observe(tinted)
        reasons = [view.apply(rgb)[1]["reason"] for _ in range(3)]
        self.assertEqual(reasons, ["confirming_pair", "confirming_pair", "tracked_pair"])

    def test_corrupt_prediction_or_observation_drains_queue(self):
        _, _, rgb = load_request("C06")
        for invalid in (np.zeros((49, 7)), np.full((50, 7), np.inf)):
            policy = GuidedPolicy("smol", "orange", "blue", lambda _: invalid)
            with self.assertRaises(ValueError):
                policy.step(rgb, rgb, np.zeros(7))
            self.assertTrue(policy.closed)
        policy = GuidedPolicy("act", "orange", "blue", lambda _: np.zeros((100, 7)))
        policy.step(rgb, rgb, np.zeros(7))
        with self.assertRaises(ValueError):
            policy.step(rgb, rgb, np.zeros(6))
        self.assertEqual(policy.cancelled, 99)
        self.assertEqual(policy.remaining, 0)
