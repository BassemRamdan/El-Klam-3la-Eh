from pathlib import Path

def test_no_forbidden_transformer_classes_in_scratch_sources():
    root=Path(__file__).resolve().parents[1]/'src'/'models'/'scratch'
    forbidden=['nn.Transformer','nn.TransformerEncoder','nn.TransformerDecoder','nn.MultiheadAttention']
    for path in root.glob('*.py'):
        source=path.read_text(encoding='utf-8')
        for token in forbidden: assert token not in source, f'{token} found in {path}'
