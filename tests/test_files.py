# Copyright (c) 2026 Avunu LLC. MIT License, see LICENSE.

"""Tests for llamaindex_edi.files."""

import unittest

from llamaindex_edi.files import INLINE_IMAGE_MAX_BYTES, is_candidate_file, is_small_image, parse_extensions


class TestCandidateFiles(unittest.TestCase):
    def test_the_extension_decides_ignoring_case(self):
        allowed = "pdf, .PNG ,jpg"
        self.assertTrue(is_candidate_file("scan.Pdf", allowed))
        self.assertTrue(is_candidate_file("logo.PNG", allowed))
        self.assertFalse(is_candidate_file("notes.txt", allowed))
        self.assertFalse(is_candidate_file("report.pdf.exe", allowed))
        self.assertFalse(is_candidate_file("pdf", allowed))
        self.assertFalse(is_candidate_file(None, allowed))
        self.assertFalse(is_candidate_file("scan.pdf", ""))
        self.assertFalse(is_candidate_file("scan.pdf", None))

    def test_extensions_are_parsed_without_dots_or_blanks(self):
        self.assertEqual(parse_extensions(" .pdf,,PNG "), {"pdf", "png"})


class TestSmallImages(unittest.TestCase):
    def test_only_a_small_image_is_small(self):
        self.assertTrue(is_small_image("logo.png", INLINE_IMAGE_MAX_BYTES - 1))
        self.assertFalse(is_small_image("logo.png", INLINE_IMAGE_MAX_BYTES))
        self.assertFalse(is_small_image("scan.pdf", 10))
        self.assertFalse(is_small_image("logo.png", None))
