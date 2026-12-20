"""CPU integration tests with synthetic judgments and token IDs."""
import unittest
from grpo_reward import prepare_update, actor_turns, components


def batch():
    rows = []
    for j in range(8):
        for i in range(8):
            group = "q" + str(i)
            rid = group + "::rollout:" + str(j)
            tr = {"id":rid, "status":"answered", "answer":"Answer: X\nEvidence: Y",
                  "turns":[{"prompt_ids":[2],"response_ids":[3,4]},
                           {"prompt_ids":[5],"response_ids":[6]}]}
            score = {"group_id":group, "rollout_id":rid, "status":"answered",
                     "outcome":int(j>=4), "grpo_advantage":999.,
                     "rubric_details":{"a":{"supported":j%2==1,"connected":j%2==1},
                                       "b":{"supported":j in (2,6),"connected":False}}}
            rows.append(dict(trajectory=tr,score=score))
    return rows


class RewardTests(unittest.TestCase):
    def test_interleaved_before_sharding(self):
        rows = batch()
        new = prepare_update(rows)
        self.assertEqual(new[8]["score"]["reward"], 0)
        self.assertEqual(new[32]["score"]["reward"], 0.7)
        self.assertEqual(new[40]["score"]["reward"], 1.0)
        self.assertEqual(rows[8]["score"]["grpo_advantage"],999.)
        for i in range(8):
            self.assertAlmostEqual(sum(x["score"]["grpo_advantage"] for x in new[i::8]),0.)
        for rank in range(4):
            turns = actor_turns(new,rank,4)
            self.assertEqual(len(turns),32)
            self.assertEqual(turns[0]["total"],3)
            self.assertEqual(turns[20]["adv"],turns[21]["adv"])
            self.assertGreater(turns[20]["adv"],turns[16]["adv"])

    def test_graph(self):
        row = batch()[8]
        row["rubrics"] = [dict(id="a",entity_slots=["E1"]),dict(id="b",entity_slots=["E0"])]
        row["score"]["entities"] = {"E0":"X","E1":"Z"}
        self.assertEqual(components(row),(0,0.))

    def test_all_wrong(self):
        rows = batch()
        for row in rows:
            row["score"]["outcome"]=0
        with self.assertRaises(ValueError):
            prepare_update(rows,"gated")

    def test_skipped_judge_in_all_wrong_group(self):
        rows = batch()
        for item in rows[::8]:
            score = item["score"]
            score.update(outcome=0, process_evaluated=False, process=0)
            del score["rubric_details"]
        result = prepare_update(rows)
        for item in result[::8]:
            self.assertEqual(item["score"]["reward"], 0)
            self.assertEqual(item["score"]["grpo_advantage"], 0)
        self.assertGreater(result[41]["score"]["grpo_advantage"], 0)
        rows[40] = batch()[40]
        with self.assertRaises(ValueError):
            prepare_update(rows)

    def test_incorrect_peer_sets_max(self):
        rows = batch()
        # One incorrect peer covers both criteria. Other peers cover at most one.
        rows[8]["score"]["rubric_details"]["b"] = dict(supported=True, connected=True)
        result = prepare_update(rows)
        self.assertEqual(result[8]["score"]["reward"], 0)
        self.assertAlmostEqual(result[40]["score"]["reward"], 0.85)
        self.assertEqual(result[41]["score"]["reward"], 1.0)

    def test_invalid(self):
        rows = batch()
        with self.assertRaises(ValueError):
            prepare_update(rows[:-1])
        rows[1]=rows[2]
        with self.assertRaises(ValueError):
            prepare_update(rows)
        row = batch()[0]
        row["score"]["status"]=row["trajectory"]["status"]="environment_error"
        with self.assertRaises(ValueError):
            components(row)
        row["score"]["status"]=row["trajectory"]["status"]="context_budget"
        self.assertEqual(components(row),(0,0.))


if __name__ == "__main__":
    unittest.main()

