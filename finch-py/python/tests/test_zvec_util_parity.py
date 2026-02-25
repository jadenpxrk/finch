from __future__ import annotations

import unittest

import finch


class FinchZvecUtilParityTest(unittest.TestCase):
    def test_require_module_success(self):
        m = finch.require_module("os")
        self.assertIsNotNone(m)
        self.assertTrue(hasattr(m, "path"))

    def test_require_module_with_submodule_success(self):
        m = finch.require_module("os.path")
        self.assertIsNotNone(m)
        self.assertTrue(hasattr(m, "join"))

    def test_require_module_import_error(self):
        with self.assertRaises(ImportError) as ctx:
            finch.require_module("nonexistent_module_for_finch_tests_12345")
        self.assertIn("Required package 'nonexistent_module_for_finch_tests_12345' is not installed.", str(ctx.exception))

    def test_require_module_with_mitigation_import_error(self):
        with self.assertRaises(ImportError) as ctx:
            finch.require_module("nonexistent_module_for_finch_tests_12345.submodule", mitigation="custom_package")
        msg = str(ctx.exception)
        self.assertIn("Required package 'custom_package' is not installed.", msg)
        self.assertIn("Module 'nonexistent_module_for_finch_tests_12345.submodule' is part of 'nonexistent_module_for_finch_tests_12345'", msg)
        self.assertIn("please pip install 'custom_package'.", msg)

