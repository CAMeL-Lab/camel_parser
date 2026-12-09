import pytest
from pandas import read_csv

from src.parse_disambiguation.feature_extraction import get_word_features_df, join_feats

@pytest.fixture
def word_analysis():
    return {'diac': 'بِسْمِ', 'lex': 'ٱِسْم', 'caphi': 'b_i_s_m_i', 
        'gloss': 'in/by_+_(the)_Name_of_+_[def.gen.]', 
        'bw': 'بِ/PREP+ٱِسْم/NOUN+ِ/CASE_DEF_GEN', 'pos': 'noun', 
        'catib6': 'PRT+NOM', 'ud': 'ADP+NOUN', 'root': 'س.م.#', 
        'pattern': 'بِ1ْ2ِ', 'prc3': '0', 'prc2': '0', 'prc1': 
        'bi_prep', 'prc0': '0', 'per': 'na', 'asp': 'na', 
        'vox': 'na', 'mod': 'na', 'form_gen': 'm', 'gen': 'm', 
        'form_num': 's', 'num': 's', 'stt': 'c', 'cas': 'g', 
        'enc0': '0', 'rat': 'i', 'source': 'lex', 'd1seg': 'بِسْمِ', 
        'd2seg': 'بِ+_سْمِ', 'd3seg': 'بِ+_سْمِ', 'atbseg': 'بِ+_سْمِ', 
        'd1tok': 'بِسْمِ', 'd2tok': 'بِ+_اِسْمِ', 'd3tok': 'بِ+_اِسْمِ', 
        'atbtok': 'بِ+_اِسْمِ', 'bwtok': 'بِ+_ٱِسْم_+ِ', 'pos_logprob': -0.4344233, 
        'lex_logprob': -3.156274, 'pos_lex_logprob': -3.156274, 
        'stem': 'بِسْمِ', 'stemgloss': 'in/by_+_(the)_Name_of_+_[def.gen.]', 'stemcat': 'FW-Wa'
    }

@pytest.fixture
def clitic_feats():
    return read_csv('data/clitic_feats.csv')

@pytest.fixture
def word_feats():
    df = read_csv('tests/test_feats.tsv', sep='\t')
    return df.astype(str).astype(object)
    

def test_get_word_features_df(word_analysis, clitic_feats, word_feats):
    tagset = "catib6"
    
    df = get_word_features_df(word_analysis, clitic_feats)
    df = df.astype(str).astype(object)
    assert word_feats.equals(df)

def test_join_feats_catib6(word_feats):
    word_feats = join_feats(word_feats, 'catib6')
    
    assert word_feats['tokens'] == ['بِ+', 'اِسْمِ']
    assert word_feats['pos_tags'] == ['PRT', 'NOM']
    assert word_feats['lemmas'] == ['بِ+', 'ٱِسْم']
    assert word_feats['feats'] == ['ud=ADP|prc3=0|prc2=0|prc1=0|prc0=na|per=na|asp=na|vox=na|mod=na|gen=na|num=na|stt=na|cas=na|enc0=0|rat=na', 'ud=NOUN|prc3=0|prc2=0|prc1=bi_prep|prc0=0|per=na|asp=na|vox=na|mod=na|gen=m|num=s|stt=c|cas=g|enc0=0|rat=i']

def test_join_feats_ud(word_feats):
    word_feats = join_feats(word_feats, 'ud')
    
    assert word_feats['tokens'] == ['بِ+', 'اِسْمِ']
    assert word_feats['pos_tags'] == ['ADP', 'NOUN']
    assert word_feats['lemmas'] == ['بِ+', 'ٱِسْم']
    assert word_feats['feats'] == ['catib6=PRT|prc3=0|prc2=0|prc1=0|prc0=na|per=na|asp=na|vox=na|mod=na|gen=na|num=na|stt=na|cas=na|enc0=0|rat=na', 'catib6=NOM|prc3=0|prc2=0|prc1=bi_prep|prc0=0|per=na|asp=na|vox=na|mod=na|gen=m|num=s|stt=c|cas=g|enc0=0|rat=i']

def fused_clitic_analysis(atbtok, catib6, ud, lex, pos, **feats):
    """An analysis of an r13 stem that contains a clitic: atbtok splits the
    clitic off, but prc1 and enc0 are 0."""
    analysis = {'atbtok': atbtok, 'catib6': catib6, 'ud': ud, 'lex': lex,
        'pos': pos, 'prc3': '0', 'prc2': '0', 'prc1': '0', 'prc0': 'na',
        'enc0': '0', 'asp': 'na', 'vox': 'na', 'mod': 'na', 'gen': 'na',
        'num': 'na', 'stt': 'na', 'cas': 'na', 'per': 'na', 'rat': 'na'
    }
    analysis.update(feats)
    return analysis

@pytest.mark.parametrize('word_analysis,tokens,token_types,pos_tags', [
    # likay
    (fused_clitic_analysis('لِ+_كَيْ', 'PRT+PRT', 'ADP+SCONJ', 'كَي', 'conj'),
     ['لِ+', 'كَيْ'], ['prc1', 'baseword'], ['conj', 'conj']),
    # walikay
    (fused_clitic_analysis('وَ+_لِ+_كَيْ', 'PRT+PRT+PRT', 'CCONJ+ADP+SCONJ', 'كَي', 'conj', prc2='wa_conj'),
     ['وَ+', 'لِ+', 'كَيْ'], ['prc2', 'prc1', 'baseword'], ['conj', 'conj', 'conj']),
    # falikay
    (fused_clitic_analysis('فَ+_لِ+_كَيْ', 'PRT+PRT+PRT', 'CCONJ+ADP+SCONJ', 'كَي', 'conj', prc2='fa_conj'),
     ['فَ+', 'لِ+', 'كَيْ'], ['prc2', 'prc1', 'baseword'], ['conj', 'conj', 'conj']),
    # fali>ano
    (fused_clitic_analysis('فَ+_لِ+_أَنْ', 'PRT+PRT+PRT', 'CCONJ+ADP+SCONJ', 'أَنْ', 'conj_sub', prc2='fa_conj'),
     ['فَ+', 'لِ+', 'أَنْ'], ['prc2', 'prc1', 'baseword'], ['conj', 'conj', 'conj_sub']),
    # wali>an~ahu
    (fused_clitic_analysis('وَ+_لِ+_أَنَّ_+هُ', 'PRT+PRT+PRT+NOM', 'CCONJ+ADP+SCONJ+PRON', 'أَنَّ', 'conj_sub', prc2='wa_sub', enc0='3ms_pron'),
     ['وَ+', 'لِ+', 'أَنَّ', '+هُ'], ['prc2', 'prc1', 'baseword', 'enc0'], ['conj', 'conj', 'conj_sub', 'pron']),
    # HiynamA
    (fused_clitic_analysis('حِينَ_+ما', 'NOM+PRT', 'NOUN+SCONJ', 'حِين', 'conj', gen='m', num='s', rat='i'),
     ['حِينَ', '+ما'], ['baseword', 'enc0'], ['conj', 'conj']),
    # waqal~amA
    (fused_clitic_analysis('وَ+_قَلَّ_+ما', 'PRT+VRB+PRT', 'CCONJ+VERB+SCONJ', 'قَلَّما', 'conj', prc2='wa_conj', rat='n'),
     ['وَ+', 'قَلَّ', '+ما'], ['prc2', 'baseword', 'enc0'], ['conj', 'conj', 'conj']),
    # Eam~A
    (fused_clitic_analysis('عَن_+ما', 'PRT+NOM', 'ADP+PRON', 'عَن', 'pron_rel', prc0='0', gen='m', num='s', stt='i', cas='u'),
     ['عَن', '+ما'], ['baseword', 'enc0'], ['pron_rel', 'pron_rel']),
    # biHayovu
    (fused_clitic_analysis('بِ+_حَيْثُ', 'PRT+NOM', 'ADP+ADV', 'حَيْثُ', 'conj', gen='u', num='u', rat='y'),
     ['بِ+', 'حَيْثُ'], ['prc1', 'baseword'], ['prep', 'conj']),
    # wA>asafAh
    (fused_clitic_analysis('وا+_أَسَف_+اه', 'PRT+NOM+PRT', 'PART+NOUN+PART', 'أَسَفاه', 'noun', prc0='0', gen='m', num='s', stt='i', cas='u', rat='i'),
     ['وا+', 'أَسَف', '+اه'], ['prc1', 'baseword', 'enc0'], ['part_voc', 'noun', 'part_voc']),
    # yAll~`h
    (fused_clitic_analysis('يا+_اللّٰه', 'PRT+NOM', 'PART+NOUN', 'ياللّٰه', 'noun', prc0='0', gen='m', num='s', stt='i', cas='u', rat='i'),
     ['يا+', 'اللّٰه'], ['prc1', 'baseword'], ['part_voc', 'noun']),
])
def test_get_word_features_df_fused_clitic(word_analysis, tokens, token_types, pos_tags, clitic_feats):
    df = get_word_features_df(word_analysis, clitic_feats)

    assert list(df['token']) == tokens
    assert list(df['token_type']) == token_types
    assert list(df['pos']) == pos_tags
