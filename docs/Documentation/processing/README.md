# Processing and mapping

`processing.cleanup.validate_timeseries` checks metadata columns, numeric time values and finiteness without rescaling data. `processing.map.regulation_map` preserves input edge order and deduplicates TF-target edges. Genes without a measured valid regulator are excluded before building padded arrays.

`processing.tfseries` selects each TF's base series and sites (T6, [design note](../tfopt/tf_series.md)). The input1 protein row (empty Psite) is the base series; without one, the TF's input3 mRNA is used and logged; a TF with neither is excluded with its edges, also logged. The TF's S_/T_/Y_ rows are its sites. input1 series are taken at the RNA times by actual time (T6c). Use the toy input1.csv as a schema example. A TF without sites has a single TF-level beta fixed at 1.
