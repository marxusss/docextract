import unittest

from tools.check_python_comments import (
    added_application_lines,
    comments_on_lines,
    is_application_source,
)


class CommentTokenTests(unittest.TestCase):
    def test_only_real_comment_tokens_are_reported(self):
        source = (
            "# real comment\n"
            'text = "# inside a string"\n'
            '"""# module docstring text"""\n'
            "def function():\n"
            '    """# docstring text\n'
            "    # comment-like docstring text\n"
            '    """\n'
            "    return 1\n"
        )
        self.assertEqual(comments_on_lines(source, set(range(1, 9))), [(1, "# real comment")])

    def test_only_added_comment_lines_are_reported(self):
        source = "# existing comment\nvalue = 1\n# added comment\n"
        self.assertEqual(comments_on_lines(source, {3}), [(3, "# added comment")])

    def test_diff_maps_only_added_application_lines(self):
        diff = (
            "diff --git a/metric_toolkit/example.py b/metric_toolkit/example.py\n"
            "--- a/metric_toolkit/example.py\n"
            "+++ b/metric_toolkit/example.py\n"
            "@@ -1,1 +1,2 @@\n"
            " value = 1\n"
            "+# new comment\n"
        )
        self.assertEqual(added_application_lines(diff), {"metric_toolkit/example.py": {2}})

    def test_test_and_tool_files_are_outside_application_scope(self):
        self.assertTrue(is_application_source("metric_toolkit/contracts.py"))
        self.assertTrue(is_application_source("extract.py"))
        self.assertFalse(is_application_source("tests/test_extraction.py"))
        self.assertFalse(is_application_source("tools/check_python_comments.py"))


if __name__ == "__main__":
    unittest.main()
