import os
import tempfile
import unittest

from overripe.core import styles


class TestStyles(unittest.TestCase):
    def test_default_is_a_neutral_preset(self):
        s = styles.resolve()
        self.assertEqual(s.name, styles.DEFAULT)
        self.assertNotIn("Ghibli", s.image)
        self.assertNotIn("Ghibli", s.video)

    def test_every_preset_keeps_the_source(self):
        for name, s in styles.PRESETS.items():
            with self.subTest(name=name):
                self.assertIn("Do not hallucinate", s.image)
                self.assertEqual(s.slug, name)

    def test_unknown_preset_names_the_presets(self):
        with self.assertRaisesRegex(ValueError, "painterly"):
            styles.resolve("nope")

    def test_custom_text_gets_faithful_and_a_stable_slug(self):
        a = styles.resolve(text="Make it look like a linocut print")
        b = styles.resolve(text="  Make it look like   a linocut print. ")
        c = styles.resolve(text="Make it look like a pencil sketch")
        self.assertTrue(a.image.endswith(styles.FAITHFUL))
        self.assertTrue(a.slug.startswith("custom-"))
        self.assertEqual(a.slug, b.slug)        # whitespace and a final full stop do not change the cache folder
        self.assertNotEqual(a.slug, c.slug)     # a different style never shares one

    def test_file_wins_over_text_and_name(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "style.txt")
            with open(p, "w") as f:
                f.write("Ink and wash\n")
            s = styles.resolve("watercolor", "something else", p)
        self.assertTrue(s.image.startswith("Ink and wash."))

    def test_empty_custom_style_is_refused(self):
        with self.assertRaises(ValueError):
            styles.resolve(text="   ")

    def test_scene_prompt_puts_the_description_first(self):
        s = styles.PRESETS["painterly"]
        self.assertEqual(styles.scene_prompt(s), s.image)
        self.assertEqual(styles.scene_prompt(s, "a red bike"), f"The scene contains: a red bike. {s.image}")

    def test_director_prompt_is_style_neutral(self):
        import inspect
        from overripe.video import director
        self.assertNotIn("Ghibli", inspect.getsource(director.get_video_script))

    def test_ghibli_full_preset_repaints_background_while_keeping_ghibli_homage(self):
        homage = styles.resolve("ghibli-homage")
        full = styles.resolve("ghibli-full")
        self.assertEqual(homage.slug, "ghibli-homage")
        self.assertEqual(full.slug, "ghibli-full")
        self.assertIn("entire background", full.image.lower())
        self.assertIn("watercolor and gouache", full.image.lower())


if __name__ == "__main__":
    unittest.main()
