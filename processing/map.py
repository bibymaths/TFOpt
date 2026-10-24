"""TF Source -> mRNA Target mappings, preserving input regulator order."""
def regulation_map(frame):
    if not {'Source','Target'}.issubset(frame.columns):
        raise ValueError('Regulation table requires Source and Target')
    if frame[['Source','Target']].isna().any().any():
        raise ValueError('Regulation edges cannot contain missing identifiers')
    result={}
    for source,target in frame[['Source','Target']].itertuples(index=False,name=None):
        source,target=str(source).strip(),str(target).strip()
        if not source or not target:
            raise ValueError('Regulation identifiers cannot be empty')
        if source not in result.setdefault(target,[]):
            result[target].append(source)
    return result
