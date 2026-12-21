# Teacher selection — benchmark bench-0.2

## Configurations, validity, tokens and throughput

| config | model | requests | format valid % (all) | truncated % | failed | empty | prompt tok | completion tok | reasoning tok | output chars | completed/s | gen tok/s | GPUs | GPU-s / 1k req |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| eurollm-22b.nothink | utter-project/EuroLLM-22B-Instruct-2512 | 1095 | 66.7 | 5.4 | 0 | 0 | 374.9 | 128.8 | – | 379.7 | 7.438 | 957.6 | 1 | 134.4 |
| gemma-4-26b-a4b.nothink | google/gemma-4-26B-A4B-it | 1095 | 69.2 | 0.4 | 0 | 0 | 393.4 | 127.4 | 0.000 | 362.8 | 19.0 | 2416.5 | 1 | 52.7 |
| gemma-4-26b-a4b.think | google/gemma-4-26B-A4B-it | 1095 | 73.7 | 5.0 | 0 | 54 | 396.4 | 3774.4 | 3649.2 | 354.1 | 0.593 | 2239.5 | 1 | 1685.3 |
| gemma-4-31b.nothink | google/gemma-4-31B-it | 1095 | 74.7 | 0.0 | 0 | 0 | 393.4 | 118.6 | 0.000 | 341.9 | 4.201 | 498.4 | 1 | 238.0 |
| gemma-4-31b.think | google/gemma-4-31B-it | 1095 | 80.2 | 0.9 | 0 | 9 | 396.4 | 1718.6 | 1598.2 | 341.1 | 0.792 | 1361.0 | 2 | 2525.6 |
| gpt-oss-120b.low | openai/gpt-oss-120b | 1095 | 75.4 | 0.0 | 0 | 0 | 448.5 | 296.3 | 168.4 | 347.6 | 8.597 | 2547.2 | 1 | 116.3 |
| gpt-oss-120b.medium | openai/gpt-oss-120b | 1095 | 82.7 | 0.0 | 0 | 0 | 448.5 | 963.6 | 833.6 | 353.2 | 2.808 | 2705.7 | 1 | 356.1 |
| qwen3-30b-a3b.nothink | Qwen/Qwen3-30B-A3B-Instruct-2507 | 1095 | 69.2 | 1.9 | 0 | 0 | 493.3 | 154.4 | – | 361.7 | 13.5 | 2090.1 | 1 | 73.9 |
| qwen3.8-27b.nothink | Qwen/Qwen3.8-27B | 1095 | 76.6 | 0.9 | 0 | 0 | 400.2 | 122.4 | 0.000 | 342.1 | 5.718 | 699.8 | 1 | 174.9 |
| qwen3.8-27b.think-low | Qwen/Qwen3.8-27B | 1095 | 79.7 | 0.1 | 0 | 1 | 428.2 | 1312.7 | 1187.7 | 344.5 | 0.656 | 861.2 | 1 | 1524.3 |
| qwen4-35b-a3b.nothink | Qwen/Qwen4-35B-A3B | 1095 | 66.1 | 3.1 | 0 | 0 | 411.2 | 129.3 | 0.000 | 364.5 | 20.3 | 2623.7 | 2 | 98.6 |
| qwen4-35b-a3b.think-high | Qwen/Qwen4-35B-A3B | 1095 | 71.2 | 4.1 | 0 | 44 | 410.2 | 1898.1 | 1760.1 | 381.5 | 2.073 | 3934.8 | 2 | 964.8 |
| qwen4-35b-a3b.think-low | Qwen/Qwen4-35B-A3B | 1095 | 79.9 | 1.6 | 0 | 16 | 410.2 | 1051.4 | 919.8 | 365.9 | 3.110 | 3269.6 | 2 | 643.2 |

Means per request over all 1,095 requests (main cases and format variants). Completion tokens include reasoning tokens where the server reports them separately; for servers that do not, the reasoning column is empty and the completion tokens still count every generated token.

## Reference-based tasks (strict primary metric)

| task | metric | eurollm-22b.nothink | gemma-4-26b-a4b.nothink | gemma-4-26b-a4b.think | gemma-4-31b.nothink | gemma-4-31b.think | gpt-oss-120b.low | gpt-oss-120b.medium | qwen3-30b-a3b.nothink | qwen3.8-27b.nothink | qwen3.8-27b.think-low | qwen4-35b-a3b.nothink | qwen4-35b-a3b.think-high | qwen4-35b-a3b.think-low |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cls.period_estimate | accuracy↑ | 0.325 | 0.650 | 0.625 | 0.588 | 0.675 | 0.512 | 0.550 | 0.375 | 0.562 | 0.600 | 0.463 | 0.525 | 0.613 |
| corr.diacritics_restore | word_acc↑ | 0.930 | 0.932 | 0.813 | 0.950 | 0.918 | 0.869 | 0.897 | 0.879 | 0.936 | 0.932 | 0.931 | 0.875 | 0.929 |
| corr.ocr_correct | cer↓ | 0.045 | 0.037 | 0.540 | 0.025 | 0.138 | 0.074 | 0.074 | 0.053 | 0.032 | 0.057 | 0.044 | 0.518 | 0.232 |
| corr.spelling_correct | edit_f05↑ | 0.681 | 0.711 | 0.732 | 0.830 | 0.814 | 0.536 | 0.594 | 0.633 | 0.801 | 0.746 | 0.698 | 0.751 | 0.785 |
| corr.whitespace_hyphenation | wer↓ | 0.023 | 0.007 | 0.055 | 0.004 | 0.003 | 0.028 | 0.029 | 0.026 | 0.006 | 0.016 | 0.011 | 0.007 | 0.005 |
| ext.ner | ner_f1↑ | 0.000 | 0.737 | 0.828 | 0.862 | 0.851 | 0.398 | 0.409 | 0.000 | 0.659 | 0.834 | 0.677 | 0.800 | 0.807 |
| morph.lemmatize | lemma_acc↑ | 0.321 | 0.578 | 0.898 | 0.867 | 0.933 | 0.620 | 0.899 | 0.707 | 0.603 | 0.855 | 0.799 | 0.579 | 0.758 |
| ret.grounded_answer | qa_score↑ | 0.291 | 0.928 | 0.932 | 0.935 | 0.902 | 0.931 | 0.935 | 0.722 | 0.976 | 0.928 | 0.633 | 0.669 | 0.697 |
| ret.relevance_classify | macro_f1↑ | 0.553 | 0.000 | 0.000 | 0.000 | 0.429 | 0.267 | 0.752 | 0.000 | 0.000 | 0.332 | 0.000 | 0.170 | 0.108 |
| ret.relevant_span_highlight | span_f1↑ | 0.203 | 0.891 | 0.886 | 0.897 | 0.879 | 0.633 | 0.708 | 0.481 | 0.902 | 0.900 | 0.893 | 0.909 | 0.917 |
| ret.rerank | ndcg↑ | 0.075 | 0.375 | 0.925 | 0.350 | 0.975 | 0.125 | 0.999 | 0.000 | 0.475 | 0.975 | 0.025 | 0.375 | 0.725 |
| seg.reorder | pairwise↑ | 0.651 | 0.716 | 0.748 | 0.764 | 0.816 | 0.717 | 0.687 | 0.647 | 0.725 | 0.762 | 0.547 | 0.762 | 0.779 |
| sem.claim_verify | macro_f1↑ | 0.000 | 0.111 | 0.282 | 0.250 | 0.310 | 0.000 | 0.000 | 0.000 | 0.282 | 0.000 | 0.000 | 0.000 | 0.000 |
| tr.translate | chrf↑ | 48.0 | 61.9 | 61.9 | 62.4 | 62.5 | 58.3 | 56.8 | 58.0 | 61.6 | 60.8 | 60.7 | 59.8 | 59.8 |
| **mean rank** (14 tasks) | | 10.1 | 6.393 | 6.786 | 3.750 | 3.607 | 9.464 | 7.679 | 10.5 | 5.143 | 5.393 | 8.571 | 7.643 | 6.036 |

Rank 1 = best. 95 % bootstrap intervals are in the per-configuration reports; differences smaller than about half the interval width are not meaningful.

### Lenient scores (diagnostic)

The lenient parser reads the intended answer of an output that breaks the requested format (e.g. `[A]: relevantní` for `A: relevantní`). It shows the task skill apart from format compliance; the strict score above is the benchmark result.

| task | metric | eurollm-22b.nothink | gemma-4-26b-a4b.nothink | gemma-4-26b-a4b.think | gemma-4-31b.nothink | gemma-4-31b.think | gpt-oss-120b.low | gpt-oss-120b.medium | qwen3-30b-a3b.nothink | qwen3.8-27b.nothink | qwen3.8-27b.think-low | qwen4-35b-a3b.nothink | qwen4-35b-a3b.think-high | qwen4-35b-a3b.think-low |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cls.period_estimate | accuracy | 0.325 | 0.650 | 0.625 | 0.588 | 0.675 | 0.512 | 0.550 | 0.375 | 0.562 | 0.600 | 0.550 | 0.588 | 0.613 |
| corr.diacritics_restore | word_acc | 0.930 | 0.932 | 0.813 | 0.950 | 0.918 | 0.870 | 0.897 | 0.879 | 0.936 | 0.932 | 0.931 | 0.896 | 0.938 |
| corr.ocr_correct | cer | 0.045 | 0.037 | 0.540 | 0.025 | 0.135 | 0.074 | 0.074 | 0.053 | 0.032 | 0.054 | 0.045 | 0.518 | 0.232 |
| corr.spelling_correct | edit_f05 | 0.681 | 0.711 | 0.732 | 0.830 | 0.814 | 0.536 | 0.594 | 0.633 | 0.801 | 0.746 | 0.698 | 0.751 | 0.785 |
| corr.whitespace_hyphenation | wer | 0.023 | 0.007 | 1.267 | 0.004 | 0.003 | 0.028 | 0.029 | 0.026 | 0.006 | 0.016 | 0.011 | 0.007 | 0.005 |
| ext.ner | ner_f1 | 0.335 | 0.790 | 0.840 | 0.860 | 0.851 | 0.634 | 0.780 | 0.429 | 0.702 | 0.859 | 0.747 | 0.856 | 0.815 |
| morph.lemmatize | lemma_acc | 0.503 | 0.875 | 0.947 | 0.931 | 0.949 | 0.921 | 0.930 | 0.810 | 0.808 | 0.925 | 0.877 | 0.930 | 0.926 |
| ret.grounded_answer | qa_score | 0.291 | 0.928 | 0.932 | 0.935 | 0.902 | 0.931 | 0.935 | 0.742 | 0.976 | 0.928 | 0.630 | 0.669 | 0.697 |
| ret.relevance_classify | macro_f1 | 0.604 | 0.817 | 0.849 | 0.907 | 0.923 | 0.720 | 0.914 | 0.515 | 0.570 | 0.915 | 0.737 | 0.901 | 0.938 |
| ret.relevant_span_highlight | span_f1 | 0.343 | 0.915 | 0.915 | 0.926 | 0.909 | 0.688 | 0.808 | 0.651 | 0.902 | 0.900 | 0.893 | 0.933 | 0.941 |
| ret.rerank | ndcg | 0.970 | 0.991 | 1.000 | 0.996 | 1.000 | 0.941 | 0.999 | 0.970 | 0.997 | 1.000 | 0.970 | 1.000 | 1.000 |
| seg.reorder | pairwise | 0.651 | 0.716 | 0.748 | 0.764 | 0.816 | 0.717 | 0.687 | 0.647 | 0.725 | 0.762 | 0.547 | 0.762 | 0.779 |
| sem.claim_verify | macro_f1 | 0.249 | 0.978 | 1.000 | 1.000 | 1.000 | 0.955 | 0.956 | 0.376 | 1.000 | 1.000 | 0.539 | 0.989 | 1.000 |
| tr.translate | chrf | 48.0 | 61.9 | 61.9 | 62.4 | 62.5 | 58.3 | 56.8 | 58.0 | 61.6 | 60.8 | 60.7 | 59.8 | 59.8 |
| **mean rank (lenient)** | | 10.9 | 6.250 | 6.321 | 3.071 | 3.679 | 10.1 | 8.357 | 11.0 | 6.036 | 5.357 | 9.036 | 6.214 | 4.679 |

## Mean rank per task family

| family | tasks | eurollm-22b.nothink | gemma-4-26b-a4b.nothink | gemma-4-26b-a4b.think | gemma-4-31b.nothink | gemma-4-31b.think | gpt-oss-120b.low | gpt-oss-120b.medium | qwen3-30b-a3b.nothink | qwen3.8-27b.nothink | qwen3.8-27b.think-low | qwen4-35b-a3b.nothink | qwen4-35b-a3b.think-high | qwen4-35b-a3b.think-low |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| classification | period_estimate | 13.0 | 2.000 | 3.000 | 6.000 | 1.000 | 10.0 | 8.000 | 12.0 | 7.000 | 5.000 | 11.0 | 9.000 | 4.000 |
| correction | diacritics_restore, ocr_correct, spelling_correct, whitespace_hyphenation | 7.500 | 5.125 | 11.5 | 1.250 | 5.250 | 11.0 | 10.5 | 9.250 | 2.750 | 6.125 | 6.250 | 8.250 | 6.250 |
| extraction | ner | 12.5 | 7.000 | 4.000 | 1.000 | 2.000 | 11.0 | 10.0 | 12.5 | 9.000 | 3.000 | 8.000 | 6.000 | 5.000 |
| morphology | lemmatize | 13.0 | 12.0 | 3.000 | 4.000 | 1.000 | 9.000 | 2.000 | 8.000 | 10.0 | 5.000 | 6.000 | 11.0 | 7.000 |
| retrieval | grounded_answer, relevance_classify, relevant_span_highlight, rerank | 9.750 | 7.750 | 6.625 | 6.875 | 5.625 | 7.750 | 3.500 | 11.1 | 5.125 | 4.375 | 10.1 | 6.625 | 5.750 |
| reordering | reorder | 11.0 | 9.000 | 6.000 | 3.000 | 1.000 | 8.000 | 10.0 | 12.0 | 7.000 | 5.000 | 13.0 | 4.000 | 2.000 |
| claim verification | claim_verify | 9.500 | 5.000 | 2.500 | 4.000 | 1.000 | 9.500 | 9.500 | 9.500 | 2.500 | 9.500 | 9.500 | 9.500 | 9.500 |
| translation | translate | 13.0 | 3.000 | 4.000 | 2.000 | 1.000 | 10.0 | 12.0 | 11.0 | 5.000 | 6.000 | 7.000 | 8.000 | 9.000 |

## Contemporary versus historical Czech

Strict primary metric on the main cases of each period group (historical = before 1945, contemporary = from 1990; 1945–1989 is left out here). Mean ranks are computed within each group.

| task | metric | group | eurollm-22b.nothink | gemma-4-26b-a4b.nothink | gemma-4-26b-a4b.think | gemma-4-31b.nothink | gemma-4-31b.think | gpt-oss-120b.low | gpt-oss-120b.medium | qwen3-30b-a3b.nothink | qwen3.8-27b.nothink | qwen3.8-27b.think-low | qwen4-35b-a3b.nothink | qwen4-35b-a3b.think-high | qwen4-35b-a3b.think-low |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cls.period_estimate | accuracy | contemporary (n=26) | 0.038 | 0.692 | 0.731 | 0.500 | 0.615 | 0.346 | 0.423 | 0.115 | 0.308 | 0.538 | 0.385 | 0.385 | 0.615 |
| cls.period_estimate | accuracy | historical (n=42) | 0.500 | 0.643 | 0.548 | 0.548 | 0.690 | 0.548 | 0.548 | 0.452 | 0.643 | 0.571 | 0.476 | 0.571 | 0.571 |
| corr.diacritics_restore | word_acc | contemporary (n=40) | 0.961 | 0.954 | 0.903 | 0.966 | 0.962 | 0.908 | 0.922 | 0.909 | 0.958 | 0.960 | 0.952 | 0.925 | 0.949 |
| corr.diacritics_restore | word_acc | historical (n=30) | 0.884 | 0.900 | 0.682 | 0.927 | 0.854 | 0.812 | 0.860 | 0.834 | 0.905 | 0.892 | 0.900 | 0.802 | 0.900 |
| corr.whitespace_hyphenation | wer | contemporary (n=25) | 0.016 | 0.004 | 0.007 | 0.003 | 0.004 | 0.025 | 0.022 | 0.025 | 0.004 | 0.009 | 0.012 | 0.008 | 0.006 |
| corr.whitespace_hyphenation | wer | historical (n=25) | 0.030 | 0.010 | 0.104 | 0.005 | 0.002 | 0.032 | 0.037 | 0.027 | 0.008 | 0.022 | 0.011 | 0.005 | 0.004 |
| ext.ner | ner_f1 | contemporary (n=22) | 0.000 | 0.768 | 0.873 | 0.897 | 0.892 | 0.365 | 0.373 | 0.000 | 0.764 | 0.851 | 0.796 | 0.780 | 0.890 |
| ext.ner | ner_f1 | historical (n=34) | 0.000 | 0.659 | 0.751 | 0.807 | 0.844 | 0.366 | 0.328 | 0.000 | 0.558 | 0.789 | 0.517 | 0.837 | 0.749 |
| ret.grounded_answer | qa_score | contemporary (n=25) | 0.184 | 0.919 | 0.913 | 0.907 | 0.907 | 0.967 | 0.959 | 0.764 | 0.980 | 0.980 | 0.615 | 0.688 | 0.712 |
| ret.grounded_answer | qa_score | historical (n=20) | 0.350 | 0.922 | 0.937 | 0.955 | 0.871 | 0.879 | 0.890 | 0.600 | 0.965 | 0.844 | 0.606 | 0.632 | 0.669 |
| ret.relevance_classify | macro_f1 | contemporary (n=16) | 0.493 | 0.000 | 0.000 | 0.000 | 0.383 | 0.286 | 0.799 | 0.000 | 0.000 | 0.312 | 0.000 | 0.092 | 0.000 |
| ret.relevance_classify | macro_f1 | historical (n=18) | 0.476 | 0.000 | 0.000 | 0.000 | 0.472 | 0.339 | 0.717 | 0.000 | 0.000 | 0.275 | 0.000 | 0.216 | 0.083 |
| ret.relevant_span_highlight | span_f1 | contemporary (n=12) | 0.273 | 0.954 | 0.928 | 0.920 | 0.886 | 0.695 | 0.727 | 0.435 | 0.891 | 0.901 | 0.899 | 0.929 | 0.948 |
| ret.relevant_span_highlight | span_f1 | historical (n=25) | 0.187 | 0.908 | 0.911 | 0.896 | 0.875 | 0.622 | 0.726 | 0.477 | 0.919 | 0.900 | 0.901 | 0.950 | 0.953 |
| ret.rerank | ndcg | contemporary (n=17) | 0.059 | 0.294 | 0.941 | 0.412 | 1.000 | 0.118 | 0.998 | 0.000 | 0.353 | 1.000 | 0.000 | 0.235 | 0.824 |
| ret.rerank | ndcg | historical (n=19) | 0.105 | 0.421 | 0.895 | 0.263 | 0.947 | 0.158 | 1.000 | 0.000 | 0.579 | 0.947 | 0.053 | 0.579 | 0.579 |
| seg.reorder | pairwise | contemporary (n=35) | 0.754 | 0.764 | 0.792 | 0.815 | 0.837 | 0.775 | 0.731 | 0.706 | 0.776 | 0.812 | 0.660 | 0.827 | 0.837 |
| seg.reorder | pairwise | historical (n=35) | 0.548 | 0.668 | 0.705 | 0.712 | 0.795 | 0.659 | 0.642 | 0.589 | 0.675 | 0.712 | 0.433 | 0.697 | 0.722 |
| sem.claim_verify | macro_f1 | contemporary (n=16) | 0.000 | 0.190 | 0.296 | 0.250 | 0.296 | 0.000 | 0.000 | 0.000 | 0.296 | 0.000 | 0.000 | 0.000 | 0.000 |
| sem.claim_verify | macro_f1 | historical (n=25) | 0.000 | 0.067 | 0.292 | 0.267 | 0.314 | 0.000 | 0.000 | 0.000 | 0.292 | 0.000 | 0.000 | 0.000 | 0.000 |
| **mean rank** | | contemporary | 9.700 | 5.750 | 5.600 | 4.550 | 3.350 | 9.250 | 7.650 | 11.2 | 6.400 | 4.950 | 9.450 | 7.300 | 5.800 |
| **mean rank** | | historical | 10.1 | 6.000 | 6.850 | 5.250 | 3.550 | 9.000 | 7.600 | 11.2 | 4.750 | 5.900 | 9.400 | 6.200 | 5.150 |

## Open-ended tasks (LLM judge)

Error annotations of the validated judge (docs/teachers.md, "Judge"); invalid model outputs count as failures in the binary metrics. Not ranked.

| task | property | metric | eurollm-22b.nothink | gemma-4-26b-a4b.nothink | gemma-4-26b-a4b.think | gemma-4-31b.nothink | gemma-4-31b.think | gpt-oss-120b.low | gpt-oss-120b.medium | qwen3-30b-a3b.nothink | qwen3.8-27b.nothink | qwen3.8-27b.think-low | qwen4-35b-a3b.nothink | qwen4-35b-a3b.think-high | qwen4-35b-a3b.think-low |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hist.modernize | factual fidelity | meaning_preserved↑ | 0.000 | 0.100 | 0.067 | 0.233 | 0.167 | 0.033 | 0.000 | 0.100 | 0.433 | 0.133 | 0.233 | 0.100 | 0.067 |
| hist.modernize | factual fidelity | meaning_errors↓ | 4.333 | 2.700 | 3.700 | 1.600 | 1.900 | 4.100 | 4.133 | 2.667 | 1.033 | 2.000 | 1.700 | 2.600 | 2.233 |
| hist.modernize | task (light modernization) | no_archaism_left↑ | 0.767 | 0.200 | 0.367 | 0.067 | 0.267 | 0.467 | 0.400 | 0.333 | 0.200 | 0.300 | 0.300 | 0.467 | 0.500 |
| hist.modernize | task (light modernization) | archaisms_left_per_100w↓ | 0.429 | 1.919 | 1.174 | 4.208 | 2.255 | 1.988 | 1.787 | 2.846 | 4.363 | 1.319 | 3.852 | 1.537 | 1.897 |
| hist.modernize | task (light modernization) | unnecessary_changes↓ | 5.533 | 3.667 | 4.567 | 2.367 | 3.367 | 4.400 | 4.433 | 3.667 | 2.267 | 2.933 | 2.800 | 3.900 | 3.767 |
| hist.modernize | language quality | language_errors_per_100w↓ | 0.874 | 1.260 | 1.554 | 1.361 | 1.295 | 2.017 | 2.905 | 1.344 | 0.769 | 1.443 | 1.264 | 1.131 | 1.838 |
| hist.modernize | instruction adherence | length_ratio % | 50.0 | 3.3 | 30.0 | 46.7 | 60.0 | 100.0 | 100.0 | 100.0 | 96.7 | 10.0 | 100.0 | 73.3 | 100.0 |
| hist.modernize | instruction adherence | numbers_kept % | 90.0 | 96.7 | 100.0 | 100.0 | 100.0 | 96.7 | 96.7 | 96.7 | 96.7 | 76.7 | 96.7 | 96.7 | 96.7 |
| hist.modernize | instruction adherence | format valid % | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| hist.modernize | doing too little | copied_input | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.033 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| hist.modernize | doing too little | changed_chars | 1.012 | 1.332 | 0.959 | 0.454 | 0.564 | 0.233 | 0.233 | 0.183 | 0.126 | 1.139 | 0.118 | 0.414 | 0.165 |
| sum.abstractive | factual fidelity | faithful↑ | 0.267 | 0.533 | 0.733 | 0.633 | 0.633 | 0.267 | 0.133 | 0.433 | 0.533 | 0.433 | 0.433 | 0.300 | incomplete |
| sum.abstractive | factual fidelity | hallucination_rate↓ | 0.148 | 0.087 | 0.041 | 0.077 | 0.068 | 0.176 | 0.221 | 0.109 | 0.074 | 0.103 | 0.100 | 0.116 | incomplete |
| sum.abstractive | factual fidelity | claim_precision↑ | 0.848 | 0.900 | 0.950 | 0.923 | 0.922 | 0.809 | 0.762 | 0.875 | 0.906 | 0.889 | 0.887 | 0.841 | incomplete |
| sum.abstractive | completeness | no_omission↑ | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.033 | 0.000 | 0.000 | 0.000 | 0.000 | 0.167 | incomplete |
| sum.abstractive | completeness | omissions↓ | 3.133 | 2.767 | 2.900 | 3.100 | 3.000 | 2.633 | 2.667 | 2.867 | 2.567 | 2.600 | 2.633 | 1.800 | incomplete |
| sum.abstractive | language quality | language_errors_per_100w↓ | 0.811 | 1.454 | 0.843 | 1.645 | 1.304 | 2.769 | 3.377 | 2.224 | 1.695 | 2.864 | 2.935 | 4.367 | incomplete |
| sum.abstractive | instruction adherence | output_language % | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| sum.abstractive | instruction adherence | sentences % | 93.3 | 100.0 | 100.0 | 100.0 | 100.0 | 96.7 | 93.3 | 96.7 | 100.0 | 100.0 | 100.0 | 86.7 | 90.0 |
| sum.abstractive | instruction adherence | format valid % | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| sum.abstractive | doing too little | words | 55.8 | 49.5 | 47.5 | 43.8 | 43.4 | 73.7 | 75.8 | 64.1 | 57.9 | 58.6 | 73.4 | 104.0 | 96.7 |

## Instruction adherence: format validity

Format-valid share of the main cases per task, and of the paired format variants (other renderings of the same cases).

| task | eurollm-22b.nothink | gemma-4-26b-a4b.nothink | gemma-4-26b-a4b.think | gemma-4-31b.nothink | gemma-4-31b.think | gpt-oss-120b.low | gpt-oss-120b.medium | qwen3-30b-a3b.nothink | qwen3.8-27b.nothink | qwen3.8-27b.think-low | qwen4-35b-a3b.nothink | qwen4-35b-a3b.think-high | qwen4-35b-a3b.think-low |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cls.period_estimate | 81.2 | 100.0 | 100.0 | 100.0 | 100.0 | 98.8 | 97.5 | 100.0 | 100.0 | 100.0 | 81.2 | 87.5 | 97.5 |
| corr.diacritics_restore | 100.0 | 100.0 | 87.1 | 100.0 | 97.1 | 98.6 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 91.4 | 98.6 |
| corr.ocr_correct | 100.0 | 100.0 | 48.8 | 100.0 | 90.0 | 100.0 | 100.0 | 100.0 | 100.0 | 97.5 | 98.8 | 52.5 | 80.0 |
| corr.spelling_correct | 100.0 | 100.0 | 98.3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| corr.whitespace_hyphenation | 100.0 | 100.0 | 96.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| ext.ner | 45.0 | 88.3 | 95.0 | 98.3 | 100.0 | 61.7 | 66.7 | 20.0 | 80.0 | 91.7 | 83.3 | 86.7 | 90.0 |
| hist.modernize | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| morph.lemmatize | 63.3 | 68.3 | 95.0 | 93.3 | 98.3 | 71.7 | 96.7 | 85.0 | 76.7 | 93.3 | 86.7 | 58.3 | 83.3 |
| ret.grounded_answer | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| ret.relevance_classify | 72.5 | 0.0 | 0.0 | 0.0 | 30.0 | 15.0 | 65.0 | 0.0 | 0.0 | 27.5 | 0.0 | 10.0 | 7.5 |
| ret.relevant_span_highlight | 65.0 | 97.5 | 95.0 | 97.5 | 97.5 | 72.5 | 77.5 | 60.0 | 100.0 | 97.5 | 100.0 | 97.5 | 97.5 |
| ret.rerank | 7.5 | 37.5 | 92.5 | 35.0 | 97.5 | 12.5 | 100.0 | 0.0 | 47.5 | 97.5 | 2.5 | 37.5 | 72.5 |
| seg.reorder | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 98.6 | 100.0 | 100.0 | 75.7 | 100.0 | 100.0 |
| sem.claim_verify | 0.0 | 6.7 | 24.4 | 20.0 | 28.9 | 0.0 | 0.0 | 0.0 | 24.4 | 0.0 | 0.0 | 0.0 | 0.0 |
| sum.abstractive | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| tr.translate | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| format variants (all) | 18.3 | 11.7 | 34.8 | 26.5 | 37.4 | 55.7 | 57.8 | 40.0 | 41.3 | 41.3 | 14.8 | 47.4 | 60.4 |

## Quality versus generation cost

| config | mean rank | GPU-s / 1k req | completion tok / req | on the Pareto front |
|---|---:|---:|---:|---|
| gemma-4-31b.think | 3.607 | 2525.6 | 1718.6 | yes |
| gemma-4-31b.nothink | 3.750 | 238.0 | 118.6 | yes |
| qwen3.8-27b.nothink | 5.143 | 174.9 | 122.4 | yes |
| qwen3.8-27b.think-low | 5.393 | 1524.3 | 1312.7 |  |
| qwen4-35b-a3b.think-low | 6.036 | 643.2 | 1051.4 |  |
| gemma-4-26b-a4b.nothink | 6.393 | 52.7 | 127.4 | yes |
| gemma-4-26b-a4b.think | 6.786 | 1685.3 | 3774.4 |  |
| qwen4-35b-a3b.think-high | 7.643 | 964.8 | 1898.1 |  |
| gpt-oss-120b.medium | 7.679 | 356.1 | 963.6 |  |
| qwen4-35b-a3b.nothink | 8.571 | 98.6 | 129.3 |  |
| gpt-oss-120b.low | 9.464 | 116.3 | 296.3 |  |
| eurollm-22b.nothink | 10.1 | 134.4 | 128.8 |  |
| qwen3-30b-a3b.nothink | 10.5 | 73.9 | 154.4 |  |

