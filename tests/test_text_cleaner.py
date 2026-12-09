from src.utils.text_cleaner import clean_mad, split_lines_words


def test_clean_mad_single_mad():
    assert clean_mad([['قال', 'ـ', 'نعم']]) == [['قال', '_', 'نعم']]

def test_clean_mad_multiple_mads():
    lines = [['قال', 'ــ', 'نعم'], ['ـــ', 'نعم', 'ـــــ']]

    assert clean_mad(lines) == [['قال', '_', 'نعم'], ['_', 'نعم', '_']]

def test_clean_mad_keeps_other_words():
    lines = [['كتـــاب', 'ـب', 'بـ', '_', '-', 'نعم']]

    assert clean_mad(lines) == lines

def test_clean_mad_after_split_lines_words():
    token_lines = split_lines_words(['قال ــ نعم .\n'])

    assert clean_mad(token_lines) == [['قال', '_', 'نعم', '.']]
