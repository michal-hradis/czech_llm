"""Training-data generation (#7): source sampling, canonical records, provenance (#21).

See docs/generation.md for the interfaces. Modules:

    exclusions   the benchmark exclusion manifest (#4), checked for every document
    pool         SourcePool: the only way generation code gets documents
    units        verbatim spans of documents (passages, sentences, ...) with character offsets
    schema       sampled task instances and canonical records (versioned, stable ids)
    interfaces   Sampler, LocalGenerator, TeacherGenerator, Reject / Skip
    sample       task eligibility, mixtures, quotas, seeded hash-order sampling
    validate     common validation of instances and records against sources and catalogue
    store        run directory: append-only, resumable, fingerprinted
    fixtures     example samplers and generators (one of each generator kind)
    render       canonical record -> catalogue example (for the #3 renderers and validators)
"""
