import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier

from service.application import Application
from service.domain import alignment, workflow
from tests._campus import ADMIN, STAFF, CampusCase


class CitationAlignmentTests(unittest.TestCase):
    @staticmethod
    def entry(key, text):
        return alignment.SequenceEntry(key=key, text=text, order=(key,))

    def test_unique_ordered_pairing_maps_every_citation(self):
        old = [self.entry("old-a", "甲句。"), self.entry("old-b", "乙句。")]
        new = [self.entry("new-a", "甲句。"), self.entry("new-b", "乙句。")]
        result = alignment.align_exact(old, new, target_old_key="old-b")
        self.assertEqual(result.maximum, 2)
        self.assertEqual([pair.new.key for pair in result.forced], ["new-a", "new-b"])
        self.assertIsNotNone(result.consensus)
        self.assertEqual(result.consensus.new.key, "new-b")
        self.assertTrue(result.unambiguous)

    def test_maximum_pairings_with_duplicate_target_are_not_consensus(self):
        old = [self.entry("old-a", "重复句。")]
        new = [self.entry("new-1", "重复句。"), self.entry("new-2", "重复句。")]
        result = alignment.align_exact(old, new, target_old_key="old-a")
        self.assertEqual(result.maximum, 1)
        self.assertEqual(result.forced, ())
        self.assertIsNone(result.consensus)

    def test_order_disambiguates_an_earlier_duplicate_but_not_latest_target(self):
        old = [self.entry("old-a", "重复句。"), self.entry("old-b", "末句。")]
        new = [
            self.entry("new-a1", "重复句。"),
            self.entry("new-a2", "重复句。"),
            self.entry("new-b", "末句。"),
        ]
        result = alignment.align_exact(old, new, target_old_key="old-b")
        self.assertEqual(result.maximum, 2)
        self.assertEqual([(pair.old.key, pair.new.key) for pair in result.forced],
                         [("old-b", "new-b")])
        self.assertEqual(result.consensus.new.key, "new-b")

    def test_reversed_order_cannot_create_a_trusted_sequence(self):
        old = [self.entry("old-a", "甲句。"), self.entry("old-b", "乙句。")]
        new = [self.entry("new-b", "乙句。"), self.entry("new-a", "甲句。")]
        result = alignment.align_exact(old, new)
        self.assertEqual(result.maximum, 1)
        self.assertEqual(result.forced, ())


class VersionCarryDialogueTests(CampusCase):
    def stage_revised_studio(self, version=2, *, key_body=None, reservation_body="新版预约需提前三天。"):
        old_key = "教师钥匙在西门服务台按票签领。"
        self.call("stage_policy", document="studio", version=version, title="校园手作间规则", sections=[
            {"section": "reservation-v2", "label": "借用预约", "body": reservation_body},
            {"section": "key-desk-v2", "label": "教师钥匙核对",
             "body": key_body if key_body is not None else "请携带工作证。" + old_key + "夜间锁柜另行通知。",
             "audiences": ["staff"]},
        ])
        self.release(version, document="studio")
        return old_key

    def test_exact_ordered_citation_carries_followup_to_new_version_location(self):
        old_key = "教师钥匙在西门服务台按票签领。"
        self.call("stage_policy", document="studio", version=1, title="校园手作间规则", sections=[
            {"section": "reservation", "label": "借用预约", "body": "旧版预约提前两天。"},
            {"section": "key", "label": "教师钥匙核对", "body": old_key, "audiences": ["staff"]},
        ])
        self.release(1, document="studio")
        self.call("open_conversation", credential=STAFF, conversation="carry")

        first = self.call("ask_policy", credential=STAFF, conversation="carry",
                           question="教师钥匙在哪里", limit=1)
        self.assertEqual(first["citations"][0]["version"], 1)
        self.assertEqual(first["citations"][0]["section"], "key")
        self.call("ask_policy", credential=STAFF, conversation="carry",
                  question="那么还有吗", limit=1)

        moved_key = self.stage_revised_studio()
        follow = self.call("ask_policy", credential=STAFF, conversation="carry",
                            question="那么还有吗", limit=1)
        self.assertEqual(follow["status"], "answered")
        citation = follow["citations"][0]
        self.assertEqual((citation["document"], citation["version"], citation["section"]),
                         ("studio", 2, "key-desk-v2"))
        self.assertEqual(citation["quote"], moved_key)
        row = self.db.execute(
            "SELECT body FROM policy_sections WHERE document='studio' AND version=2 AND section='key-desk-v2'"
        ).fetchone()
        self.assertEqual(row["body"][citation["start"]:citation["end"]], moved_key)
        self.assertEqual(follow["context_sections"][0], {
            "document": "studio", "version": 2, "section": "key-desk-v2", "label": "教师钥匙核对",
        })

        # Rereading an old turn still validates its original pointer against the
        # currently visible version; a replaced source leaves the citation blank.
        history = self.call("conversation_history", credential=STAFF, conversation="carry")
        self.assertEqual([turn["turn"] for turn in history["turns"]], [1, 2, 3])
        self.assertEqual(history["turns"][0]["citations"], [])
        self.assertEqual(history["turns"][1]["citations"], [])
        old_turn = self.call("cite_conversation_turn", credential=STAFF,
                             conversation="carry", turn=1)
        self.assertEqual(old_turn["status"], "no_evidence")
        self.assertEqual(old_turn["citations"], [])
        validation = self.call("verify_citations", credential=STAFF,
                               citations=[first["citations"][0]])
        self.assertEqual(validation["valid_count"], 0)

    def test_group_change_filters_carried_anchor_and_restore_reauthorizes(self):
        old_key = "换组权限钥匙句。"
        self.call("stage_policy", document="scope-carry", version=1, title="权限换版", sections=[
            {"section": "old-key", "label": "旧钥匙", "body": old_key, "audiences": ["staff"]},
        ])
        self.release(1, document="scope-carry")
        self.call("open_conversation", credential=STAFF, conversation="scope-talk")
        self.call("ask_policy", credential=STAFF, conversation="scope-talk",
                  question="换组权限钥匙", limit=1)

        self.call("stage_policy", document="scope-carry", version=2, title="权限换版", sections=[
            {"section": "public-note", "label": "公开说明", "body": "公开预约规则。"},
            {"section": "new-key", "label": "新钥匙", "body": "新位置前缀。" + old_key,
             "audiences": ["staff"]},
        ])
        self.release(2, document="scope-carry")
        carried = self.call("ask_policy", credential=STAFF, conversation="scope-talk",
                            question="那么还有吗", limit=1)
        self.assertEqual(carried["citations"][0]["section"], "new-key")

        self.call("update_membership", principal="reader-staff", groups=[], enabled=True)
        denied = self.call("ask_policy", credential=STAFF, conversation="scope-talk",
                           question="那么还有吗", limit=1)
        self.assertEqual(denied["status"], "no_evidence")
        self.assertEqual(denied["context_sections"], [])
        self.assertNotIn(old_key, json.dumps(denied, ensure_ascii=False))

        self.call("update_membership", principal="reader-staff", groups=["staff"], enabled=True)
        restored = self.call("ask_policy", credential=STAFF, conversation="scope-talk",
                             question="那么还有吗", limit=1)
        self.assertEqual(restored["status"], "answered")
        self.assertEqual(restored["citations"][0]["version"], 2)
        self.assertEqual(restored["citations"][0]["section"], "new-key")
        self.assertIn(old_key, restored["answer"])

    def test_ambiguous_duplicate_new_sentence_does_not_carry_anchor(self):
        duplicate = "重复规则句。"
        self.call("stage_policy", document="duplicate-doc", version=1, title="重复规章", sections=[
            {"section": "old-rule", "label": "旧规则", "body": duplicate},
        ])
        self.release(1, document="duplicate-doc")
        self.call("open_conversation", credential=STAFF, conversation="ambiguous")
        asked = self.call("ask_policy", credential=STAFF, conversation="ambiguous",
                           question="重复规则句在哪里", limit=1)
        self.assertEqual(asked["citations"][0]["quote"], duplicate)

        self.call("stage_policy", document="duplicate-doc", version=2, title="重复规章", sections=[
            {"section": "new-rule", "label": "新规则", "body": duplicate + duplicate},
        ])
        self.release(2, document="duplicate-doc")
        follow = self.call("ask_policy", credential=STAFF, conversation="ambiguous",
                           question="那么还有吗", limit=1)
        self.assertEqual(follow["status"], "no_evidence")
        self.assertEqual(follow["citations"], [])
        self.assertEqual(follow["context_sections"], [])

    def test_cleared_root_excludes_chain_but_independent_search_remains(self):
        root_text = "链上钥匙放在北区工具柜。"
        schedule_text = "排班表贴在一层公告栏。"
        self.call("stage_policy", document="chain-doc", version=1, title="链路规章", sections=[
            {"section": "root", "label": "根引文", "body": root_text, "audiences": ["staff"]},
            {"section": "independent", "label": "独立排班", "body": schedule_text},
        ])
        self.release(1, document="chain-doc")
        self.call("open_conversation", credential=STAFF, conversation="chain-talk")

        root_answer = self.call("ask_policy", credential=STAFF, conversation="chain-talk",
                                question="链上钥匙在哪里", limit=1)
        self.assertIn("北区工具柜", root_answer["answer"])
        chain_answer = self.call("ask_policy", credential=STAFF, conversation="chain-talk",
                                 question="那么还有吗", limit=1)
        self.assertEqual(chain_answer["citations"][0]["section"], "root")
        raw_chain = json.loads(self.db.execute(
            "SELECT cited_offsets FROM policy_turns WHERE conversation='chain-talk' AND turn=2"
        ).fetchone()[0])
        self.assertFalse(raw_chain[0]["lineage"]["independent"])
        self.assertEqual(raw_chain[0]["lineage"]["sources"], [{"turn": 1, "index": 0}])

        cleared = self.call("clear_conversation_context", credential=STAFF,
                            conversation="chain-talk", through=1)
        self.assertEqual(cleared["redacted_turns"], 1)

        blocked = self.call("ask_policy", credential=STAFF, conversation="chain-talk",
                            question="那么还有吗", limit=1)
        self.assertEqual(blocked["turn"], 3)
        self.assertEqual(blocked["status"], "no_evidence")
        self.assertEqual(blocked["context_sections"], [])

        independent = self.call("ask_policy", credential=STAFF, conversation="chain-talk",
                                question="排班表贴在一层公告栏", limit=1)
        self.assertEqual(independent["turn"], 4)
        self.assertEqual(independent["citations"][0]["section"], "independent")

        carried = self.call("ask_policy", credential=STAFF, conversation="chain-talk",
                            question="那么还有吗", limit=1)
        self.assertEqual(carried["turn"], 5)
        self.assertEqual(carried["status"], "answered")
        self.assertEqual(carried["citations"][0]["section"], "independent")
        self.assertIn("公告栏", carried["answer"])
        self.assertEqual(carried["context_sections"][0]["section"], "independent")

        history = self.call("conversation_history", credential=STAFF, conversation="chain-talk")
        self.assertEqual([turn["turn"] for turn in history["turns"]], [1, 2, 3, 4, 5])
        self.assertEqual(history["turns"][0]["citations"], [])
        # The uncleared chain turn is still an old answer to reread; only its
        # ability to continue the new follow-up is revoked by ancestry.
        self.assertEqual(history["turns"][1]["citations"][0]["section"], "root")

    def test_cleared_old_root_excludes_carried_revision_chain(self):
        old_key = "换版链路钥匙句。"
        self.call("stage_policy", document="carry-chain", version=1, title="换版链路", sections=[
            {"section": "old-root", "label": "旧根", "body": old_key, "audiences": ["staff"]},
        ])
        self.release(1, document="carry-chain")
        self.call("open_conversation", credential=STAFF, conversation="carry-chain")
        self.call("ask_policy", credential=STAFF, conversation="carry-chain",
                  question="换版链路钥匙", limit=1)
        self.call("ask_policy", credential=STAFF, conversation="carry-chain",
                  question="那么还有吗", limit=1)

        self.call("stage_policy", document="carry-chain", version=2, title="换版链路", sections=[
            {"section": "new-root", "label": "新根", "body": "新前缀。" + old_key,
             "audiences": ["staff"]},
        ])
        self.release(2, document="carry-chain")
        migrated = self.call("ask_policy", credential=STAFF, conversation="carry-chain",
                             question="那么还有吗", limit=1)
        self.assertEqual(migrated["citations"][0]["version"], 2)
        self.assertEqual(migrated["citations"][0]["section"], "new-root")

        self.call("clear_conversation_context", credential=STAFF,
                  conversation="carry-chain", through=1)
        blocked = self.call("ask_policy", credential=STAFF, conversation="carry-chain",
                            question="那么还有吗", limit=1)
        self.assertEqual(blocked["status"], "no_evidence")
        self.assertEqual(blocked["context_sections"], [])


class ConcurrentCarryTests(unittest.TestCase):
    def test_concurrent_asks_and_lifecycle_keep_distinct_turns(self):
        with TemporaryDirectory() as directory:
            app = Application(Path(directory) / "concurrent.sqlite3",
                              workflow.configure, workflow.ACTIONS, workflow.REPLAY_ACTIONS)
            app.dispatch("bootstrap_policy_site", {"credential": ADMIN})
            app.dispatch("register_reader", {"credential": ADMIN, "principal": "staff",
                                             "reader_credential": STAFF, "groups": ["staff"]})
            app.dispatch("stage_policy", {"credential": ADMIN, "document": "concurrent",
                                          "version": 1, "title": "并发", "sections": [
                {"section": "schedule", "label": "排班", "body": "排班表在一层公告栏。"},
                {"section": "key", "label": "钥匙", "body": "并发钥匙锚句。", "audiences": ["staff"]},
            ]})
            app.dispatch("publish_policy", {"credential": ADMIN, "document": "concurrent", "version": 1})
            app.dispatch("open_conversation", {"credential": STAFF, "conversation": "talk"})

            barrier = Barrier(5)

            def ask(index):
                barrier.wait(timeout=10)
                result, _ = app.dispatch("ask_policy", {
                    "credential": STAFF, "conversation": "talk",
                    "question": "排班表在一层公告栏", "limit": 1,
                })
                return index, result

            def lifecycle():
                barrier.wait(timeout=10)
                for version in range(2, 5):
                    app.dispatch("update_membership", {
                        "credential": ADMIN, "principal": "staff",
                        "groups": ["staff"] if version % 2 else [], "enabled": True,
                    })
                    app.dispatch("stage_policy", {"credential": ADMIN, "document": "concurrent",
                                                 "version": version, "title": "并发换版", "sections": [
                        {"section": "schedule", "label": "排班", "body": "排班表在一层公告栏。"},
                        {"section": f"key-{version}", "label": "钥匙",
                         "body": f"版本{version}前缀。并发钥匙锚句。", "audiences": ["staff"]},
                    ]})
                    app.dispatch("publish_policy", {"credential": ADMIN, "document": "concurrent",
                                                    "version": version})
                    app.dispatch("update_membership", {
                        "credential": ADMIN, "principal": "staff", "groups": ["staff"], "enabled": True,
                    })
                return True

            with ThreadPoolExecutor(max_workers=5) as pool:
                ask_futures = [pool.submit(ask, index) for index in range(4)]
                lifecycle_future = pool.submit(lifecycle)
                answers = [future.result() for future in ask_futures]
                self.assertTrue(lifecycle_future.result())

            self.assertEqual({result["turn"] for _, result in answers}, {1, 2, 3, 4})
            self.assertTrue(all(result["citations"] and result["citations"][0]["section"] == "schedule"
                                for _, result in answers))
            with app.storage.connection() as db:
                count = db.execute(
                    "SELECT COUNT(*) FROM policy_turns WHERE conversation='talk'"
                ).fetchone()[0]
                publication = db.execute(
                    "SELECT version,mode FROM policy_publication WHERE document='concurrent'"
                ).fetchone()
            self.assertEqual(count, 4)
            self.assertEqual(tuple(publication), (4, "active"))


if __name__ == "__main__":
    unittest.main()
