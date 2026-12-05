import sys
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, decoders

import test_native
from rs_tipo_native.exclusion import TagExclusion, normalize, parse_excluded, effective_exclusions
from rs_tipo_native.generation import Completion, choose_token, complete
from rs_tipo_native.expansion import expand_owned
from rs_tipo_native.nodes import RSTIPOPrompt


def tokenizer():
    vocab = {'[UNK]': 0, 'red': 1, 'hair': 2, 'dress': 3, ',': 4, 'red_hair': 5,
             'hairs': 6, 'blue': 7}
    t = Tokenizer(models.WordPiece(vocab, unk_token='[UNK]'))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    t.decoder = decoders.WordPiece(cleanup=False)
    return t


class ExclusionTests(unittest.TestCase):
    def test_spaces_underscores_case_and_weights(self):
        self.assertEqual(parse_excluded('LONG_HAIR, long hair\n(long  hair:1.2), 1.5::long_hair::'), ('long hair',))
        self.assertEqual(normalize('ＲＥＤ＿ＨＡＩＲ'), 'red hair')

    def test_multitoken_and_single_token_alternative_encodings(self):
        c = TagExclusion(tokenizer(), parse_excluded('red hair'))
        self.assertTrue(c.allows([], 1))
        self.assertFalse(c.allows([1], 2))
        self.assertFalse(c.allows([], 5))
        self.assertTrue(c.allows([1], 3))
        self.assertTrue(c.allows([7, 2, 4, 1], 3))
        self.assertEqual(c.report()['blocked_candidates'], 2)

    def test_no_substring_block_in_longer_complete_tag(self):
        c = TagExclusion(tokenizer(), ('hair',))
        self.assertTrue(c.allows([1], 2))  # red hair is not the tag hair
        self.assertTrue(c.allows([], 6))  # hairs is not hair
        self.assertFalse(c.allows([], 2))

    def test_source_phrases_override_only_matching_exclusions(self):
        tags = parse_excluded('heart-shaped pupils, red hair, blue eyes, watermark')
        for source in ('(RED_HAIR:1.2), heart-shaped pupils',
                       '1.3::red_hair, heart-shaped pupils ::',
                       'Adult with red hair and heart-shaped pupils.'):
            with self.subTest(source=source):
                self.assertEqual(effective_exclusions(tags, (source,)), ('blue eyes', 'watermark'))
        self.assertEqual(effective_exclusions(('hair', 'red hair'), ('chair, red hairs',)),
                         ('hair', 'red hair'))
        self.assertEqual(effective_exclusions(('red hair',), ('red', 'hair')), ('red hair',))
        self.assertEqual(effective_exclusions(tags, ('garden',)), tags)

    def test_both_backends_ignore_source_conflicts_and_leave_inactive_exclusions(self):
        for family, runtime in (('gemma_tipo', 'gemma_runtime'), ('tipo_2_1', 'tipo_runtime')):
            with self.subTest(family=family), \
                 patch('rs_tipo_native.interface.pipe_adapter', return_value=None), \
                 patch(f'rs_tipo_native.{runtime}.run_scene', return_value=(
                     '(heart-shaped pupils:1.3)', ('(RED_HAIR:1.2), smiling',), {})) as run:
                result = RSTIPOPrompt().expand(model_family=family, character_count=1,
                    common_prompt='(heart-shaped pupils:1.3)', character1='(RED_HAIR:1.2)',
                    character2='blue eyes', excluded_tags='heart-shaped pupils, red hair, blue eyes, watermark')
                self.assertEqual(run.call_args.kwargs['excluded'], ('blue eyes', 'watermark'))
                self.assertEqual(result['result'][1:3],
                    ('(heart-shaped pupils:1.3)', '(RED_HAIR:1.2), smiling'))

    def test_owned_expansion_filters_conflicts_before_sampling_and_keeps_weights(self):
        raw = Completion('smiling<|eos|>', [], 1, 'eos', .01)
        with patch('rs_tipo_native.expansion.complete', return_value=raw) as run:
            output, _ = expand_owned(None, test_native.make_tokenizer(), 'garden',
                '(RED_HAIR:1.2)', excluded_tags='red hair, watermark', protect_source=False)
        self.assertEqual(run.call_args.kwargs['excluded_tags'], 'watermark')
        self.assertEqual(output, '(RED_HAIR:1.2), smiling')

    def test_owned_expansion_drops_excluded_tag_groups_before_budgeting(self):
        raw = Completion('(blue eyes, WATER_MARK:1.2), skirt, short skirt<|eos|>', [], 1, 'eos', .01)
        with patch('rs_tipo_native.expansion.complete', return_value=raw):
            output, report = expand_owned(None, test_native.make_tokenizer(), 'garden',
                '(RED_HAIR:1.2)', excluded_tags='water mark, skirt', protect_source=False,
                max_added_tags=1)
        self.assertEqual(output, '(RED_HAIR:1.2), short skirt')
        self.assertEqual(report['rejected_tags'], [
            {'tag': '(blue eyes, WATER_MARK:1.2)', 'reason': 'excluded tag'},
            {'tag': 'skirt', 'reason': 'excluded tag'},
        ])

    def test_native_scene_allows_substring_inside_other_word_in_both_formats(self):
        from rs_tipo_native.tipo_runtime import run_scene
        comfy = ModuleType('comfy'); comfy.__path__ = []
        mm = ModuleType('comfy.model_management')
        mm.throw_exception_if_processing_interrupted = Mock()
        utils = ModuleType('comfy.utils'); utils.ProgressBar = Mock()
        text = 'An adult stands inside the cathedral.'
        with patch.dict(sys.modules, {'comfy': comfy, 'comfy.model_management': mm, 'comfy.utils': utils}), \
             patch('rs_tipo_native.runtime.acquire_model', return_value=(object(), object())), \
             patch('rs_tipo_native.tipo_runtime.expand_owned', return_value=('adult, cathedral',
                 {'text': 'cathedral', 'seconds': .01})), \
             patch('rs_tipo_native.tipo_runtime.complete', return_value=Completion(text, [], 1, 'eos', .01)):
            for format_name, expected in (('tags', 'adult, cathedral'), ('natural_language', text)):
                with self.subTest(output_format=format_name):
                    _, slots, _ = run_scene('', ('adult',), excluded=('cat',), output_format=format_name)
                    self.assertEqual(slots, (expected,))

    def test_native_scene_filters_conflicts_through_output_validation(self):
        from rs_tipo_native.tipo_runtime import run_scene
        comfy = ModuleType('comfy'); comfy.__path__ = []
        mm = ModuleType('comfy.model_management')
        mm.throw_exception_if_processing_interrupted = Mock()
        utils = ModuleType('comfy.utils'); utils.ProgressBar = Mock()
        text = 'adult with heart-shaped pupils, smiling'
        raw = Completion(text, [], 1, 'eos', .01)
        for output_format in ('tags', 'natural_language'):
            with self.subTest(output_format=output_format), \
                 patch.dict(sys.modules, {'comfy': comfy, 'comfy.model_management': mm,
                    'comfy.utils': utils}), \
                 patch('rs_tipo_native.runtime.acquire_model', return_value=(object(), object())), \
                 patch('rs_tipo_native.tipo_runtime.expand_owned', return_value=(text,
                    {'text': text, 'seconds': .01})) as expand, \
                 patch('rs_tipo_native.tipo_runtime.complete', return_value=raw) as complete_call:
                scene, slots, _ = run_scene('heart-shaped pupils', ('heart-shaped pupils',),
                    excluded=('heart-shaped pupils', 'watermark'), expand_common=True,
                    output_format=output_format)
                self.assertEqual((scene, slots), (text, (text,)))
                call = expand if output_format == 'tags' else complete_call
                self.assertEqual(call.call_count, 2)
                self.assertTrue(all(c.kwargs['excluded_tags'] == 'watermark' for c in call.call_args_list))

    def test_sampling_rechecks_topk_and_greedy_after_block(self):
        for temp in (0., .5):
            hits = []
            def allowed(t):
                hits.append(t)
                return t == 2
            token = choose_token(torch.tensor([3., 2., 1.]), [], torch.Generator().manual_seed(0),
                                 temperature=temp, top_k=1, token_allowed=allowed)
            self.assertEqual(token, 2)
            self.assertEqual(hits, [0, 1, 2])

    def test_dead_end_and_cancellation_are_explicit(self):
        with self.assertRaisesRegex(RuntimeError, 'every next token'):
            choose_token(torch.ones(3), [], torch.Generator(), token_allowed=lambda _: False)
        def cancel():
            raise InterruptedError('cancel')
        with self.assertRaises(InterruptedError):
            choose_token(torch.ones(3), [], torch.Generator(), token_allowed=lambda _: False, interrupt=cancel)

    def test_unrelated_exclusion_preserves_token_ids_and_request_isolation(self):
        m, t = test_native.make_model(), test_native.make_tokenizer()
        args = dict(max_new_tokens=8, seed=12)
        before = complete(m, t, 'girl', **args)
        unrelated = complete(m, t, 'girl', excluded_tags='red_hair', **args)
        self.assertEqual(before.token_ids, unrelated.token_ids)
        self.assertEqual(unrelated.exclusion['blocked_candidates'], 0)
        complete(m, t, 'girl', excluded_tags='x4', **args)
        self.assertEqual(before.token_ids, complete(m, t, 'girl', **args).token_ids)

    def test_special_tokens_and_limits_not_accepted(self):
        for invalid in ('<|eos|>', ','.join('tag'+str(i) for i in range(257))):
            with self.assertRaises(ValueError):
                parse_excluded(invalid)
