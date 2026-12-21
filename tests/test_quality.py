import unittest

from crawl_demo import chain, quality
from crawl_demo.storage import CorpusStore

TOPIC = 'jensen_rumor_geopolitics'
WHEN = '2026-11-20T00:00:00Z'


class InfoScoreTests(unittest.TestCase):
    def test_empty_and_noise_carry_no_information(self):
        for text in ['', 'Yep', '哈哈哈哈', '转发微博', 'www.theguardian.com/us-news/2026...',
                     "Bluesky's Top 10 Trending Words (past 10min): nvidia x44", '啊啊啊啊啊啊啊啊',
                     'deanblundell.substack.com/p/video-blan...', '🤬🤬🤬🤮', 'Wow.😂🤙', 'Oh...',
                     '@a.bsky.social @b.bsky.social', '#华人华侨区别# #按摩店被捅# #梁杰财家人#']:
            self.assertEqual(quality.info_score(text)[0], 0.0, text)

    def test_long_chinese_text_with_repeated_ai_is_not_repetitive(self):
        text = ('美国 AI 禁令来了，A 股 AI 要变天？英伟达一夜蒸发 7900 亿，AI 和半导体板块被拖累。'
                '国产 AI 芯片需要先消化禁令影响，再看 AI 模型训练侧的突破，AI 产业链短期承压。') * 3
        self.assertNotIn('repetitive', quality.info_score(text)[1])
        self.assertIn('repetitive', quality.info_score('spam spam spam spam spam spam spam spam spam spam eggs')[1])

    def test_short_emotion_and_single_hashtag_are_kept_with_low_info(self):
        for text in ['WTF', 'Brilliant', 'Prison', '#CorruptAF', '#英伟达回应黄仁勋年薪降至1美元#']:
            score, reasons = quality.info_score(text)
            self.assertEqual(score, 0.1, text)
            self.assertNotIn(reasons[0], quality.GARBAGE_REASONS)

    def test_decorative_unicode_letters_count_as_words(self):
        self.assertGreaterEqual(quality.info_score('𝙏𝙧𝙖𝙙𝙚 𝙒𝙖𝙧 𝙞𝙨 𝙖 𝙧𝙚𝙖𝙙𝙚𝙧-𝙨𝙪𝙥𝙥𝙤𝙧𝙩𝙚𝙙 𝙥𝙪𝙗𝙡𝙞𝙘𝙖𝙩𝙞𝙤𝙣')[0], 0.5)

    def test_long_english_is_not_flagged_repetitive(self):
        text = ('Nvidia general counsel contradicts Jensen Huang in Congress over China chip controls, '
                'according to testimony released on Tuesday.')
        score, reasons = quality.info_score(text)
        self.assertGreaterEqual(score, 0.7)
        self.assertIn('attribution', reasons)

    def test_short_reply_is_low_but_not_zero(self):
        self.assertEqual(quality.info_score("no he didn't???")[0], 0.3)


class RelevanceTests(unittest.TestCase):
    def setUp(self):
        self.m = quality.TopicMatcher(quality.TOPIC_PROFILES[TOPIC])

    def test_anchor_and_event_required_for_full_relevance(self):
        self.assertEqual(self.m.relevance('Jensen Huang affair confirmed')[0], 1.0)
        self.assertEqual(self.m.relevance('Nvidia GeForce driver update is out')[0], 0.45)
        self.assertEqual(self.m.relevance('Labour committed to ban on conversion practices')[0], 0.4)
        self.assertEqual(self.m.relevance('Best TV streaming this week')[0], 0.0)

    def test_traditional_chinese_and_subtopic(self):
        self.assertEqual(self.m.relevance('時間線：黃仁勳出軌與黃樂間諜疑雲')[0], 1.0)
        self.assertEqual(self.m.relevance('US extends chip sale restrictions to more Asian countries')[0], 0.6)

    def test_english_terms_match_whole_words(self):
        self.assertEqual(self.m.relevance('Nvidia urban planning')[0], 0.45)


class ScoreTopicTests(unittest.TestCase):
    def setUp(self):
        self.store = CorpusStore(':memory:')
        self.addCleanup(self.store.close)

    def add_post(self, post_id, text, when=WHEN):
        self.store.upsert_social_posts(TOPIC, [
            {'platform': 'bluesky', 'post_id': post_id, 'text': text, 'post_time': when},
        ])

    def add_replies(self, post_id, replies):
        self.store.upsert_interactions(TOPIC, 'bluesky', post_id, {'replies': [
            {'comment_id': cid, 'parent_id': parent, 'depth': depth, 'text': text, 'post_time': WHEN}
            for cid, parent, depth, text in replies
        ]})

    def scored(self):
        rows = quality.score_topic(self.store, TOPIC)
        self.store.upsert_quality_scores(TOPIC, quality.SCORER_VERSION, rows)
        texts = {}
        for table in ('social_posts', 'interactions'):
            for r in self.store.conn.execute(f'SELECT id, text FROM {table}'):
                texts[(table, r['id'])] = r['text']
        return {texts[(r['target_table'], r['target_id'])]: r for r in rows}

    def test_comment_tree_follows_its_root_post(self):
        self.add_post('on', 'Nvidia CEO Jensen Huang acknowledges affair with alleged Chinese spy')
        self.add_post('off', 'Playing Control on a GeForce PC tonight, the lighting is stunning')
        self.add_replies('on', [
            ('r1', 'on', 1, "no he didn't???"),
            ('r2', 'r1', 2, 'Meanwhile egg prices doubled again this week'),
            ('r3', 'on', 1, 'Yep'),
            ('r5', 'on', 1, 'WTF'),
        ])
        self.add_replies('off', [('r4', 'off', 1, 'Jensen Huang affair is all over the news, the board is panicking')])
        rows = self.scored()
        self.assertEqual(rows["no he didn't???"]['label'], 'keep')
        self.assertEqual(rows['WTF']['label'], 'keep')
        turn = rows['Meanwhile egg prices doubled again this week']
        self.assertEqual(turn['label'], 'keep')
        self.assertIn('off_topic_reply', turn['reasons'])
        self.assertEqual(rows['Yep']['label'], 'drop')
        under_off = rows['Jensen Huang affair is all over the news, the board is panicking']
        self.assertEqual(under_off['label'], 'drop')
        self.assertIn('root_off_topic', under_off['reasons'])

    def test_link_card_and_weibo_full_text_count_for_relevance(self):
        self.store.upsert_social_posts(TOPIC, [
            {'platform': 'bluesky', 'post_id': 'card', 'text': 'READ THIS PLS www.nytimes.com/2026/11/07/b...',
             'post_time': WHEN, 'embed_text': 'Nvidia CEO Jensen Huang admits affair with alleged spy'},
            {'platform': 'weibo', 'post_id': 'long', 'text': '巴菲特的大姐叫Doris ... 全文', 'post_time': WHEN,
             'full_text': '巴菲特的大姐叫Doris。另外，黄仁勋承认出轨，英伟达董事会展开调查。'},
        ])
        self.add_replies('card', [('c1', 'card', 1, 'Thank you, Olga.')])
        rows = self.scored()
        self.assertEqual(rows['READ THIS PLS www.nytimes.com/2026/11/07/b...']['rel_score'], 1.0)
        self.assertEqual(rows['Thank you, Olga.']['label'], 'keep')
        self.assertEqual(rows['巴菲特的大姐叫Doris ... 全文']['rel_score'], 1.0)

    def test_later_copies_of_the_same_text_are_duplicates(self):
        text = 'Who is the next Jensen Huang mistress to be revealed? Wrong answers only'
        self.add_post('a', text, '2026-11-20T00:00:00Z')
        self.add_post('b', text + ' :', '2026-11-21T00:00:00Z')
        rows = quality.score_topic(self.store, TOPIC)
        labels = sorted((r['target_id'], r['label'], r['reasons'][0]) for r in rows)
        self.assertEqual(labels[0][1], 'keep')
        self.assertEqual(labels[1][1:], ('drop', 'duplicate'))

    def test_post_also_collected_as_a_reply_keeps_the_post_copy(self):
        text = 'Jensen Huang affair: the Nvidia board has to act now, this is absurd'
        self.add_post('root', 'Nvidia CEO Jensen Huang acknowledges affair with alleged Chinese spy')
        self.add_post('quoter', text)
        self.add_replies('root', [('quoter', 'root', 1, text)])
        rows = quality.score_topic(self.store, TOPIC)
        by_table = {(r['target_table'], r['reasons'][0] == 'duplicate') for r in rows
                    if (r['target_table'], r['target_id']) != ('social_posts', 1)}
        self.assertEqual(by_table, {('social_posts', False), ('interactions', True)})

    def test_duplicate_order_compares_timestamps_in_utc(self):
        text = 'Who is the next Jensen Huang mistress to be revealed? Wrong answers only'
        self.add_post('late', text, '2026-11-20T00:00:00-03:00')   # 03:00 UTC
        self.add_post('early', text, '2026-11-20T01:00:00Z')
        rows = {r['target_id']: r for r in quality.score_topic(self.store, TOPIC)}
        self.assertEqual(rows[1]['reasons'][0], 'duplicate')
        self.assertNotEqual(rows[2]['reasons'][0], 'duplicate')

    def test_news_without_anchor_in_title_or_body_is_dropped(self):
        self.store.upsert_news(TOPIC, [{
            'article_url': 'https://example.invalid/labour', 'title': 'Labour conference diary',
            'content': 'Ministers discussed a ban on single-use vapes.', 'published_at': WHEN,
            'content_scope': 'full_text',
        }])
        [row] = quality.score_topic(self.store, TOPIC)
        self.assertEqual((row['label'], row['reasons'][-1]), ('drop', 'no_anchor'))

    def test_chain_skips_dropped_rows_once_scored(self):
        self.add_post('on', 'Nvidia CEO Jensen Huang acknowledges affair with alleged Chinese spy')
        self.add_post('empty', '')
        self.assertEqual(len(chain._load_docs(self.store, TOPIC)), 2)
        self.scored()
        docs = chain._load_docs(self.store, TOPIC)
        self.assertEqual([d['ref'] for d in docs], ['post:on'])


if __name__ == '__main__':
    unittest.main()
