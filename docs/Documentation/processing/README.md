# Processing and mapping

`processing.cleanup.validate_timeseries` checks metadata columns, numeric time values and finiteness without rescaling data. `processing.map.regulation_map` preserves input edge order and deduplicates TF-target edges. Genes without a measured valid regulator are excluded before building padded arrays.

The legacy loader uses the first accepted S_/T_/Y_ row as protein proxy and later accepted rows as phosphosites. This convention is preserved, not a claim that a phosphosite measurement is a direct protein-abundance measurement. Use the toy input1.csv as a schema example. mRNA fallback for a TF is retained. A TF with only its first accepted row has no additional sites and beta=1.
