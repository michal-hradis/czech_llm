# Teacher selection — benchmark bench-0.2

## Configurations, validity, tokens and throughput

| config | model | requests | format valid % (all) | truncated % | failed | empty | prompt tok | completion tok | reasoning tok | output chars | completed/s | gen tok/s | GPUs | GPU-s / 1k req |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| claude-haiku-5.5.medium | anthropic/claude-haiku-5.5 | 1095 | 81.1 | 0.0 | 0 | 0 | 535.9 | 773.4 | 607.7 | 343.4 | 8.008 | 6192.9 | API | – |
| claude-haiku-5.5.none | anthropic/claude-haiku-5.5 | 1095 | 69.2 | 7.3 | 0 | 0 | 533.9 | 174.1 | 0.000 | 364.6 | 28.1 | 4898.3 | API | – |
| command-a-plus.think | CohereLabs/command-a-plus-05-2026-w4a4 | 1095 | 80.3 | 0.1 | 0 | 1 | 432.4 | 1689.5 | 0.000 | 343.7 | 0.452 | 764.2 | 2 | 4421.5 |
| eurollm-22b.nothink | utter-project/EuroLLM-22B-Instruct-2512 | 1095 | 66.7 | 5.4 | 0 | 0 | 374.9 | 128.8 | – | 379.7 | 7.438 | 957.6 | 1 | 134.4 |
| gemini-3.5-flash-lite.medium | google/gemini-3.5-flash-lite | 1095 | 83.0 | 0.0 | 0 | 0 | 380.4 | 1476.6 | 1353.0 | 351.6 | 7.268 | 10731.5 | API | – |
| gemini-3.5-flash-lite.minimal | google/gemini-3.5-flash-lite | 1095 | 71.1 | 0.0 | 0 | 0 | 381.4 | 124.6 | 0.000 | 354.7 | 47.4 | 5899.2 | API | – |
| gemma-4-26b-a4b.nothink | google/gemma-4-26B-A4B-it | 1095 | 69.2 | 0.4 | 0 | 0 | 393.4 | 127.4 | 0.000 | 362.8 | 19.0 | 2416.5 | 1 | 52.7 |
| gemma-4-26b-a4b.think | google/gemma-4-26B-A4B-it | 1095 | 73.7 | 5.0 | 0 | 54 | 396.4 | 3774.4 | 3649.2 | 354.1 | 0.593 | 2239.5 | 1 | 1685.3 |
| gemma-4-31b.nothink | google/gemma-4-31B-it | 1095 | 74.7 | 0.0 | 0 | 0 | 393.4 | 118.6 | 0.000 | 341.9 | 4.201 | 498.4 | 1 | 238.0 |
| gemma-4-31b.think | google/gemma-4-31B-it | 1095 | 80.2 | 0.9 | 0 | 9 | 396.4 | 1718.6 | 1598.2 | 341.1 | 0.792 | 1361.0 | 2 | 2525.6 |
| gpt-6-luna.medium | openai/gpt-6-luna | 1095 | 84.7 | 0.0 | 0 | 0 | 387.5 | 468.4 | 348.8 | 334.9 | 8.042 | 3767.3 | API | – |
| gpt-6-luna.none | openai/gpt-6-luna | 1095 | 80.6 | 0.0 | 0 | 0 | 387.5 | 115.5 | 0.000 | 328.0 | 22.9 | 2647.7 | API | – |
| gpt-oss-120b.low | openai/gpt-oss-120b | 1095 | 75.4 | 0.0 | 0 | 0 | 448.5 | 296.3 | 168.4 | 347.6 | 8.597 | 2547.2 | 1 | 116.3 |
| gpt-oss-120b.medium | openai/gpt-oss-120b | 1095 | 82.7 | 0.0 | 0 | 0 | 448.5 | 963.6 | 833.6 | 353.2 | 2.808 | 2705.7 | 1 | 356.1 |
| mistral-5-nano.high | mistralai/mistral-5-nano | 1095 | 84.6 | 3.5 | 0 | 37 | 418.4 | 2880.0 | 2760.5 | 325.2 | 2.873 | 8275.4 | API | – |
| mistral-5-nano.low | mistralai/mistral-5-nano | 1095 | 85.3 | 0.9 | 0 | 10 | 418.4 | 1316.4 | 1193.0 | 334.5 | 6.051 | 7965.2 | API | – |
| qwen3-30b-a3b.nothink | Qwen/Qwen3-30B-A3B-Instruct-2507 | 1095 | 69.2 | 1.9 | 0 | 0 | 493.3 | 154.4 | – | 361.7 | 13.5 | 2090.1 | 1 | 73.9 |
| qwen3.8-27b.nothink | Qwen/Qwen3.8-27B | 1095 | 76.6 | 0.9 | 0 | 0 | 400.2 | 122.4 | 0.000 | 342.1 | 5.718 | 699.8 | 1 | 174.9 |
| qwen3.8-27b.think-low | Qwen/Qwen3.8-27B | 1095 | 79.7 | 0.1 | 0 | 1 | 428.2 | 1312.7 | 1187.7 | 344.5 | 0.656 | 861.2 | 1 | 1524.3 |
| qwen4-35b-a3b.nothink | Qwen/Qwen4-35B-A3B | 1095 | 66.1 | 3.1 | 0 | 0 | 411.2 | 129.3 | 0.000 | 364.5 | 20.3 | 2623.7 | 2 | 98.6 |
| qwen4-35b-a3b.think-high | Qwen/Qwen4-35B-A3B | 1095 | 71.2 | 4.1 | 0 | 44 | 410.2 | 1898.1 | 1760.1 | 381.5 | 2.073 | 3934.8 | 2 | 964.8 |
| qwen4-35b-a3b.think-low | Qwen/Qwen4-35B-A3B | 1095 | 79.9 | 1.6 | 0 | 16 | 410.2 | 1051.4 | 919.8 | 365.9 | 3.110 | 3269.6 | 2 | 643.2 |

Means per request over all 1,095 requests (main cases and format variants). Completion tokens include reasoning tokens where the server reports them separately; for servers that do not, the reasoning column is empty and the completion tokens still count every generated token.

## Reference-based tasks (strict primary metric)

| task | metric | claude-haiku-5.5.medium | claude-haiku-5.5.none | command-a-plus.think | eurollm-22b.nothink | gemini-3.5-flash-lite.medium | gemini-3.5-flash-lite.minimal | gemma-4-26b-a4b.nothink | gemma-4-26b-a4b.think | gemma-4-31b.nothink | gemma-4-31b.think | gpt-6-luna.medium | gpt-6-luna.none | gpt-oss-120b.low | gpt-oss-120b.medium | mistral-5-nano.high | mistral-5-nano.low | qwen3-30b-a3b.nothink | qwen3.8-27b.nothink | qwen3.8-27b.think-low | qwen4-35b-a3b.nothink | qwen4-35b-a3b.think-high | qwen4-35b-a3b.think-low |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cls.period_estimate | accuracy↑ | 0.388 | 0.575 | 0.425 | 0.325 | 0.787 | 0.625 | 0.650 | 0.625 | 0.588 | 0.675 | 0.725 | 0.713 | 0.512 | 0.550 | 0.550 | 0.525 | 0.375 | 0.562 | 0.600 | 0.463 | 0.525 | 0.613 |
| corr.diacritics_restore | word_acc↑ | 0.973 | 0.950 | 0.918 | 0.930 | 0.980 | 0.965 | 0.932 | 0.813 | 0.950 | 0.918 | 0.981 | 0.969 | 0.869 | 0.897 | 0.952 | 0.959 | 0.879 | 0.936 | 0.932 | 0.931 | 0.875 | 0.929 |
| corr.ocr_correct | cer↓ | 0.019 | 0.063 | 0.069 | 0.045 | 0.018 | 0.021 | 0.037 | 0.540 | 0.025 | 0.138 | 0.013 | 0.018 | 0.074 | 0.074 | 0.413 | 0.131 | 0.053 | 0.032 | 0.057 | 0.044 | 0.518 | 0.232 |
| corr.spelling_correct | edit_f05↑ | 0.858 | 0.762 | 0.659 | 0.681 | 0.829 | 0.842 | 0.711 | 0.732 | 0.830 | 0.814 | 0.841 | 0.812 | 0.536 | 0.594 | 0.836 | 0.802 | 0.633 | 0.801 | 0.746 | 0.698 | 0.751 | 0.785 |
| corr.whitespace_hyphenation | wer↓ | 0.007 | 0.009 | 0.030 | 0.023 | 0.006 | 0.007 | 0.007 | 0.055 | 0.004 | 0.003 | 0.009 | 0.011 | 0.028 | 0.029 | 0.010 | 0.009 | 0.026 | 0.006 | 0.016 | 0.011 | 0.007 | 0.005 |
| ext.ner | ner_f1↑ | 0.838 | 0.276 | 0.353 | 0.000 | 0.879 | 0.529 | 0.737 | 0.828 | 0.862 | 0.851 | 0.843 | 0.595 | 0.398 | 0.409 | 0.854 | 0.835 | 0.000 | 0.659 | 0.834 | 0.677 | 0.800 | 0.807 |
| morph.lemmatize | lemma_acc↑ | 0.795 | 0.610 | 0.735 | 0.321 | 0.927 | 0.829 | 0.578 | 0.898 | 0.867 | 0.933 | 0.944 | 0.907 | 0.620 | 0.899 | 0.940 | 0.930 | 0.707 | 0.603 | 0.855 | 0.799 | 0.579 | 0.758 |
| ret.grounded_answer | qa_score↑ | 0.824 | 0.619 | 0.743 | 0.291 | 0.963 | 0.912 | 0.928 | 0.932 | 0.935 | 0.902 | 0.868 | 0.813 | 0.931 | 0.935 | 0.899 | 0.905 | 0.722 | 0.976 | 0.928 | 0.633 | 0.669 | 0.697 |
| ret.relevance_classify | macro_f1↑ | 0.837 | 0.155 | 0.732 | 0.553 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.429 | 0.000 | 0.000 | 0.267 | 0.752 | 0.744 | 0.588 | 0.000 | 0.000 | 0.332 | 0.000 | 0.170 | 0.108 |
| ret.relevant_span_highlight | span_f1↑ | 0.922 | 0.443 | 0.730 | 0.203 | 0.887 | 0.872 | 0.891 | 0.886 | 0.897 | 0.879 | 0.830 | 0.823 | 0.633 | 0.708 | 0.936 | 0.934 | 0.481 | 0.902 | 0.900 | 0.893 | 0.909 | 0.917 |
| ret.rerank | ndcg↑ | 1.000 | 0.788 | 0.922 | 0.075 | 0.724 | 0.225 | 0.375 | 0.925 | 0.350 | 0.975 | 0.525 | 0.050 | 0.125 | 0.999 | 0.724 | 0.475 | 0.000 | 0.475 | 0.975 | 0.025 | 0.375 | 0.725 |
| seg.reorder | pairwise↑ | 0.749 | 0.497 | 0.661 | 0.651 | 0.795 | 0.784 | 0.716 | 0.748 | 0.764 | 0.816 | 0.797 | 0.758 | 0.717 | 0.687 | 0.682 | 0.739 | 0.647 | 0.725 | 0.762 | 0.547 | 0.762 | 0.779 |
| sem.claim_verify | macro_f1↑ | 0.000 | 0.147 | 0.078 | 0.000 | 0.140 | 0.042 | 0.111 | 0.282 | 0.250 | 0.310 | 0.000 | 0.042 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.282 | 0.000 | 0.000 | 0.000 | 0.000 |
| tr.translate | chrf↑ | 61.4 | 62.2 | 60.4 | 48.0 | 62.8 | 57.0 | 61.9 | 61.9 | 62.4 | 62.5 | 61.7 | 61.4 | 58.3 | 56.8 | 61.7 | 61.6 | 58.0 | 61.6 | 60.8 | 60.7 | 59.8 | 59.8 |
| **mean rank** (14 tasks) | | 7.893 | 13.1 | 14.9 | 17.9 | 5.143 | 10.4 | 11.2 | 11.7 | 7.250 | 6.536 | 7.571 | 10.7 | 16.4 | 13.6 | 9.250 | 9.750 | 18.5 | 9.964 | 10.3 | 15.4 | 14.0 | 11.5 |
| **mean rank, gold-reference tasks** (8) | | 8.625 | 12.4 | 17.2 | 18.0 | 3.125 | 7.812 | 11.2 | 14.1 | 6.250 | 6.500 | 3.500 | 7.125 | 17.9 | 16.6 | 10.6 | 10.4 | 18.0 | 10.8 | 11.7 | 14.9 | 14.9 | 11.5 |

Rank 1 = best. Intervals of every score and of the mean rank: section "Confidence intervals". Gold-reference tasks: references not made by the LLM annotators (silver tasks: ext.ner, ret.grounded_answer, ret.relevance_classify, ret.relevant_span_highlight, ret.rerank, sem.claim_verify).

### Lenient scores (diagnostic)

The lenient parser reads the intended answer of an output that breaks the requested format (e.g. `[A]: relevantní` for `A: relevantní`). It shows the task skill apart from format compliance; the strict score above is the benchmark result.

| task | metric | claude-haiku-5.5.medium | claude-haiku-5.5.none | command-a-plus.think | eurollm-22b.nothink | gemini-3.5-flash-lite.medium | gemini-3.5-flash-lite.minimal | gemma-4-26b-a4b.nothink | gemma-4-26b-a4b.think | gemma-4-31b.nothink | gemma-4-31b.think | gpt-6-luna.medium | gpt-6-luna.none | gpt-oss-120b.low | gpt-oss-120b.medium | mistral-5-nano.high | mistral-5-nano.low | qwen3-30b-a3b.nothink | qwen3.8-27b.nothink | qwen3.8-27b.think-low | qwen4-35b-a3b.nothink | qwen4-35b-a3b.think-high | qwen4-35b-a3b.think-low |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cls.period_estimate | accuracy | 0.600 | 0.575 | 0.425 | 0.325 | 0.787 | 0.625 | 0.650 | 0.625 | 0.588 | 0.675 | 0.725 | 0.713 | 0.512 | 0.550 | 0.550 | 0.525 | 0.375 | 0.562 | 0.600 | 0.550 | 0.588 | 0.613 |
| corr.diacritics_restore | word_acc | 0.973 | 0.950 | 0.918 | 0.930 | 0.980 | 0.965 | 0.932 | 0.813 | 0.950 | 0.918 | 0.981 | 0.969 | 0.870 | 0.897 | 0.952 | 0.959 | 0.879 | 0.936 | 0.932 | 0.931 | 0.896 | 0.938 |
| corr.ocr_correct | cer | 0.019 | 0.063 | 0.084 | 0.045 | 0.018 | 0.021 | 0.037 | 0.540 | 0.025 | 0.135 | 0.013 | 0.018 | 0.074 | 0.074 | 0.413 | 0.131 | 0.053 | 0.032 | 0.054 | 0.045 | 0.518 | 0.232 |
| corr.spelling_correct | edit_f05 | 0.858 | 0.762 | 0.659 | 0.681 | 0.829 | 0.842 | 0.711 | 0.732 | 0.830 | 0.814 | 0.841 | 0.812 | 0.536 | 0.594 | 0.836 | 0.802 | 0.633 | 0.801 | 0.746 | 0.698 | 0.751 | 0.785 |
| corr.whitespace_hyphenation | wer | 0.007 | 0.009 | 0.030 | 0.023 | 0.006 | 0.007 | 0.007 | 1.267 | 0.004 | 0.003 | 0.009 | 0.011 | 0.028 | 0.029 | 0.010 | 0.009 | 0.026 | 0.006 | 0.016 | 0.011 | 0.007 | 0.005 |
| ext.ner | ner_f1 | 0.865 | 0.600 | 0.587 | 0.335 | 0.882 | 0.758 | 0.790 | 0.840 | 0.860 | 0.851 | 0.899 | 0.767 | 0.634 | 0.780 | 0.885 | 0.875 | 0.429 | 0.702 | 0.859 | 0.747 | 0.856 | 0.815 |
| morph.lemmatize | lemma_acc | 0.931 | 0.882 | 0.854 | 0.503 | 0.961 | 0.942 | 0.875 | 0.947 | 0.931 | 0.949 | 0.965 | 0.948 | 0.921 | 0.930 | 0.940 | 0.941 | 0.810 | 0.808 | 0.925 | 0.877 | 0.930 | 0.926 |
| ret.grounded_answer | qa_score | 0.819 | 0.612 | 0.741 | 0.291 | 0.963 | 0.912 | 0.928 | 0.932 | 0.935 | 0.902 | 0.868 | 0.813 | 0.931 | 0.935 | 0.899 | 0.905 | 0.742 | 0.976 | 0.928 | 0.630 | 0.669 | 0.697 |
| ret.relevance_classify | macro_f1 | 0.913 | 0.690 | 0.850 | 0.604 | 0.931 | 0.784 | 0.817 | 0.849 | 0.907 | 0.923 | 0.852 | 0.788 | 0.720 | 0.914 | 0.917 | 0.929 | 0.515 | 0.570 | 0.915 | 0.737 | 0.901 | 0.938 |
| ret.relevant_span_highlight | span_f1 | 0.922 | 0.608 | 0.773 | 0.343 | 0.946 | 0.924 | 0.915 | 0.915 | 0.926 | 0.909 | 0.889 | 0.823 | 0.688 | 0.808 | 0.936 | 0.934 | 0.651 | 0.902 | 0.900 | 0.893 | 0.933 | 0.941 |
| ret.rerank | ndcg | 1.000 | 0.988 | 0.997 | 0.970 | 0.999 | 0.967 | 0.991 | 1.000 | 0.996 | 1.000 | 0.993 | 0.963 | 0.941 | 0.999 | 0.999 | 1.000 | 0.970 | 0.997 | 1.000 | 0.970 | 1.000 | 1.000 |
| seg.reorder | pairwise | 0.749 | 0.497 | 0.661 | 0.651 | 0.795 | 0.784 | 0.716 | 0.748 | 0.764 | 0.816 | 0.797 | 0.758 | 0.717 | 0.687 | 0.682 | 0.739 | 0.647 | 0.725 | 0.762 | 0.547 | 0.762 | 0.779 |
| sem.claim_verify | macro_f1 | 1.000 | 0.653 | 0.978 | 0.249 | 1.000 | 0.978 | 0.978 | 1.000 | 1.000 | 1.000 | 0.978 | 0.865 | 0.955 | 0.956 | 0.978 | 1.000 | 0.376 | 1.000 | 1.000 | 0.539 | 0.989 | 1.000 |
| tr.translate | chrf | 61.4 | 62.2 | 60.4 | 48.0 | 62.8 | 57.0 | 61.9 | 61.9 | 62.4 | 62.5 | 61.7 | 61.4 | 58.3 | 56.8 | 61.7 | 61.6 | 58.0 | 61.6 | 60.8 | 60.7 | 59.8 | 59.8 |
| **mean rank (lenient)** | | 7.107 | 15.3 | 16.9 | 19.2 | 3.143 | 9.821 | 11.2 | 11.2 | 6.750 | 6.857 | 6.786 | 11.0 | 17.3 | 14.5 | 9.786 | 8.500 | 19.1 | 11.3 | 10.1 | 16.4 | 11.6 | 9.071 |

## Mean rank per task family

| family | tasks | claude-haiku-5.5.medium | claude-haiku-5.5.none | command-a-plus.think | eurollm-22b.nothink | gemini-3.5-flash-lite.medium | gemini-3.5-flash-lite.minimal | gemma-4-26b-a4b.nothink | gemma-4-26b-a4b.think | gemma-4-31b.nothink | gemma-4-31b.think | gpt-6-luna.medium | gpt-6-luna.none | gpt-oss-120b.low | gpt-oss-120b.medium | mistral-5-nano.high | mistral-5-nano.low | qwen3-30b-a3b.nothink | qwen3.8-27b.nothink | qwen3.8-27b.think-low | qwen4-35b-a3b.nothink | qwen4-35b-a3b.think-high | qwen4-35b-a3b.think-low |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| classification | period_estimate | 20.0 | 11.0 | 19.0 | 22.0 | 1.000 | 6.500 | 5.000 | 6.500 | 10.0 | 4.000 | 2.000 | 3.000 | 17.0 | 13.5 | 13.5 | 15.5 | 21.0 | 12.0 | 9.000 | 18.0 | 15.5 | 8.000 |
| correction | diacritics_restore, ocr_correct, spelling_correct, whitespace_hyphenation | 3.500 | 11.0 | 17.8 | 14.8 | 3.750 | 5.250 | 10.9 | 20.2 | 5.500 | 10.5 | 4.000 | 7.000 | 19.2 | 18.8 | 11.0 | 10.8 | 17.0 | 8.000 | 13.4 | 13.5 | 15.2 | 12.0 |
| extraction | ner | 6.000 | 20.0 | 19.0 | 21.5 | 1.000 | 16.0 | 12.0 | 9.000 | 2.000 | 4.000 | 5.000 | 15.0 | 18.0 | 17.0 | 3.000 | 7.000 | 21.5 | 14.0 | 8.000 | 13.0 | 11.0 | 10.0 |
| morphology | lemmatize | 13.0 | 18.0 | 15.0 | 22.0 | 5.000 | 11.0 | 21.0 | 8.000 | 9.000 | 3.000 | 1.000 | 6.000 | 17.0 | 7.000 | 2.000 | 4.000 | 16.0 | 19.0 | 10.0 | 12.0 | 20.0 | 14.0 |
| retrieval | grounded_answer, relevance_classify, relevant_span_highlight, rerank | 4.750 | 15.0 | 10.8 | 17.2 | 10.0 | 14.4 | 12.2 | 9.875 | 11.4 | 8.625 | 14.1 | 17.1 | 13.0 | 6.250 | 6.375 | 7.375 | 19.1 | 9.250 | 6.625 | 16.9 | 12.1 | 10.5 |
| reordering | reorder | 10.0 | 22.0 | 18.0 | 19.0 | 3.000 | 4.000 | 15.0 | 11.0 | 6.000 | 1.000 | 2.000 | 9.000 | 14.0 | 16.0 | 17.0 | 12.0 | 20.0 | 13.0 | 8.000 | 21.0 | 7.000 | 5.000 |
| claim verification | claim_verify | 16.5 | 5.000 | 8.000 | 16.5 | 6.000 | 9.500 | 7.000 | 2.500 | 4.000 | 1.000 | 16.5 | 9.500 | 16.5 | 16.5 | 16.5 | 16.5 | 16.5 | 2.500 | 16.5 | 16.5 | 16.5 | 16.5 |
| translation | translate | 12.0 | 4.000 | 15.0 | 22.0 | 1.000 | 20.0 | 5.000 | 6.000 | 3.000 | 2.000 | 7.000 | 11.0 | 18.0 | 21.0 | 8.000 | 9.000 | 19.0 | 10.0 | 13.0 | 14.0 | 16.0 | 17.0 |

## Contemporary versus historical Czech

Strict primary metric on the main cases of each period group (historical = before 1945, contemporary = from 1990; 1945–1989 is left out here). Mean ranks are computed within each group.

| task | metric | group | claude-haiku-5.5.medium | claude-haiku-5.5.none | command-a-plus.think | eurollm-22b.nothink | gemini-3.5-flash-lite.medium | gemini-3.5-flash-lite.minimal | gemma-4-26b-a4b.nothink | gemma-4-26b-a4b.think | gemma-4-31b.nothink | gemma-4-31b.think | gpt-6-luna.medium | gpt-6-luna.none | gpt-oss-120b.low | gpt-oss-120b.medium | mistral-5-nano.high | mistral-5-nano.low | qwen3-30b-a3b.nothink | qwen3.8-27b.nothink | qwen3.8-27b.think-low | qwen4-35b-a3b.nothink | qwen4-35b-a3b.think-high | qwen4-35b-a3b.think-low |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cls.period_estimate | accuracy | contemporary (n=26) | 0.269 | 0.308 | 0.500 | 0.038 | 0.769 | 0.654 | 0.692 | 0.731 | 0.500 | 0.615 | 0.615 | 0.577 | 0.346 | 0.423 | 0.385 | 0.423 | 0.115 | 0.308 | 0.538 | 0.385 | 0.385 | 0.615 |
| cls.period_estimate | accuracy | historical (n=42) | 0.381 | 0.714 | 0.333 | 0.500 | 0.810 | 0.619 | 0.643 | 0.548 | 0.548 | 0.690 | 0.762 | 0.714 | 0.548 | 0.548 | 0.619 | 0.548 | 0.452 | 0.643 | 0.571 | 0.476 | 0.571 | 0.571 |
| corr.diacritics_restore | word_acc | contemporary (n=40) | 0.982 | 0.965 | 0.941 | 0.961 | 0.987 | 0.975 | 0.954 | 0.903 | 0.966 | 0.962 | 0.984 | 0.971 | 0.908 | 0.922 | 0.978 | 0.976 | 0.909 | 0.958 | 0.960 | 0.952 | 0.925 | 0.949 |
| corr.diacritics_restore | word_acc | historical (n=30) | 0.960 | 0.929 | 0.884 | 0.884 | 0.971 | 0.951 | 0.900 | 0.682 | 0.927 | 0.854 | 0.977 | 0.965 | 0.812 | 0.860 | 0.914 | 0.934 | 0.834 | 0.905 | 0.892 | 0.900 | 0.802 | 0.900 |
| corr.whitespace_hyphenation | wer | contemporary (n=25) | 0.008 | 0.008 | 0.034 | 0.016 | 0.006 | 0.008 | 0.004 | 0.007 | 0.003 | 0.004 | 0.009 | 0.014 | 0.025 | 0.022 | 0.009 | 0.009 | 0.025 | 0.004 | 0.009 | 0.012 | 0.008 | 0.006 |
| corr.whitespace_hyphenation | wer | historical (n=25) | 0.005 | 0.011 | 0.027 | 0.030 | 0.005 | 0.007 | 0.010 | 0.104 | 0.005 | 0.002 | 0.010 | 0.007 | 0.032 | 0.037 | 0.012 | 0.010 | 0.027 | 0.008 | 0.022 | 0.011 | 0.005 | 0.004 |
| ext.ner | ner_f1 | contemporary (n=22) | 0.881 | 0.408 | 0.366 | 0.000 | 0.929 | 0.518 | 0.768 | 0.873 | 0.897 | 0.892 | 0.890 | 0.678 | 0.365 | 0.373 | 0.882 | 0.875 | 0.000 | 0.764 | 0.851 | 0.796 | 0.780 | 0.890 |
| ext.ner | ner_f1 | historical (n=34) | 0.822 | 0.082 | 0.374 | 0.000 | 0.814 | 0.588 | 0.659 | 0.751 | 0.807 | 0.844 | 0.784 | 0.542 | 0.366 | 0.328 | 0.813 | 0.756 | 0.000 | 0.558 | 0.789 | 0.517 | 0.837 | 0.749 |
| ret.grounded_answer | qa_score | contemporary (n=25) | 0.820 | 0.599 | 0.718 | 0.184 | 0.953 | 0.940 | 0.919 | 0.913 | 0.907 | 0.907 | 0.834 | 0.793 | 0.967 | 0.959 | 0.895 | 0.922 | 0.764 | 0.980 | 0.980 | 0.615 | 0.688 | 0.712 |
| ret.grounded_answer | qa_score | historical (n=20) | 0.816 | 0.562 | 0.745 | 0.350 | 0.967 | 0.906 | 0.922 | 0.937 | 0.955 | 0.871 | 0.892 | 0.806 | 0.879 | 0.890 | 0.878 | 0.859 | 0.600 | 0.965 | 0.844 | 0.606 | 0.632 | 0.669 |
| ret.relevance_classify | macro_f1 | contemporary (n=16) | 0.835 | 0.273 | 0.768 | 0.493 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.383 | 0.000 | 0.000 | 0.286 | 0.799 | 0.847 | 0.518 | 0.000 | 0.000 | 0.312 | 0.000 | 0.092 | 0.000 |
| ret.relevance_classify | macro_f1 | historical (n=18) | 0.875 | 0.101 | 0.772 | 0.476 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.472 | 0.000 | 0.000 | 0.339 | 0.717 | 0.701 | 0.672 | 0.000 | 0.000 | 0.275 | 0.000 | 0.216 | 0.083 |
| ret.relevant_span_highlight | span_f1 | contemporary (n=12) | 0.926 | 0.448 | 0.784 | 0.273 | 0.926 | 0.928 | 0.954 | 0.928 | 0.920 | 0.886 | 0.822 | 0.882 | 0.695 | 0.727 | 0.920 | 0.920 | 0.435 | 0.891 | 0.901 | 0.899 | 0.929 | 0.948 |
| ret.relevant_span_highlight | span_f1 | historical (n=25) | 0.934 | 0.446 | 0.736 | 0.187 | 0.914 | 0.888 | 0.908 | 0.911 | 0.896 | 0.875 | 0.838 | 0.831 | 0.622 | 0.726 | 0.960 | 0.947 | 0.477 | 0.919 | 0.900 | 0.901 | 0.950 | 0.953 |
| ret.rerank | ndcg | contemporary (n=17) | 1.000 | 0.811 | 0.881 | 0.059 | 0.822 | 0.294 | 0.294 | 0.941 | 0.412 | 1.000 | 0.529 | 0.000 | 0.118 | 0.998 | 0.704 | 0.471 | 0.000 | 0.353 | 1.000 | 0.000 | 0.235 | 0.824 |
| ret.rerank | ndcg | historical (n=19) | 1.000 | 0.724 | 0.942 | 0.105 | 0.684 | 0.158 | 0.421 | 0.895 | 0.263 | 0.947 | 0.579 | 0.105 | 0.158 | 1.000 | 0.842 | 0.526 | 0.000 | 0.579 | 0.947 | 0.053 | 0.579 | 0.579 |
| seg.reorder | pairwise | contemporary (n=35) | 0.764 | 0.530 | 0.728 | 0.754 | 0.816 | 0.805 | 0.764 | 0.792 | 0.815 | 0.837 | 0.828 | 0.800 | 0.775 | 0.731 | 0.741 | 0.804 | 0.706 | 0.776 | 0.812 | 0.660 | 0.827 | 0.837 |
| seg.reorder | pairwise | historical (n=35) | 0.735 | 0.463 | 0.595 | 0.548 | 0.774 | 0.762 | 0.668 | 0.705 | 0.712 | 0.795 | 0.767 | 0.716 | 0.659 | 0.642 | 0.622 | 0.674 | 0.589 | 0.675 | 0.712 | 0.433 | 0.697 | 0.722 |
| sem.claim_verify | macro_f1 | contemporary (n=16) | 0.000 | 0.278 | 0.111 | 0.000 | 0.190 | 0.000 | 0.190 | 0.296 | 0.250 | 0.296 | 0.000 | 0.111 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.296 | 0.000 | 0.000 | 0.000 | 0.000 |
| sem.claim_verify | macro_f1 | historical (n=25) | 0.000 | 0.074 | 0.067 | 0.000 | 0.067 | 0.067 | 0.067 | 0.292 | 0.267 | 0.314 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.292 | 0.000 | 0.000 | 0.000 | 0.000 |
| **mean rank** | | contemporary | 9.400 | 14.1 | 14.0 | 17.4 | 5.700 | 10.1 | 9.550 | 8.900 | 8.200 | 5.750 | 10.2 | 13.3 | 15.7 | 13.2 | 10.4 | 9.800 | 19.4 | 10.8 | 8.900 | 16.4 | 12.6 | 9.300 |
| **mean rank** | | historical | 7.600 | 13.1 | 13.7 | 18.0 | 5.650 | 9.950 | 11.0 | 11.7 | 9.300 | 6.250 | 9.250 | 12.0 | 15.8 | 13.4 | 9.250 | 10.4 | 19.3 | 9.100 | 10.9 | 16.6 | 10.7 | 10.1 |

## Open-ended tasks (LLM judge)

Error annotations of the validated judge (docs/teachers.md, "Judge"); invalid model outputs count as failures in the binary metrics. Not ranked.

| task | property | metric | claude-haiku-5.5.medium | claude-haiku-5.5.none | command-a-plus.think | eurollm-22b.nothink | gemini-3.5-flash-lite.medium | gemini-3.5-flash-lite.minimal | gemma-4-26b-a4b.nothink | gemma-4-26b-a4b.think | gemma-4-31b.nothink | gemma-4-31b.think | gpt-6-luna.medium | gpt-6-luna.none | gpt-oss-120b.low | gpt-oss-120b.medium | mistral-5-nano.high | mistral-5-nano.low | qwen3-30b-a3b.nothink | qwen3.8-27b.nothink | qwen3.8-27b.think-low | qwen4-35b-a3b.nothink | qwen4-35b-a3b.think-high | qwen4-35b-a3b.think-low |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hist.modernize | factual fidelity | meaning_preserved↑ | 0.300 | 0.267 | 0.033 | 0.000 | 0.167 | 0.167 | 0.100 | 0.067 | 0.233 | 0.167 | 0.400 | 0.233 | 0.033 | 0.000 | 0.200 | 0.133 | 0.100 | 0.433 | 0.133 | 0.233 | 0.100 | 0.067 |
| hist.modernize | factual fidelity | meaning_errors↓ | 1.567 | 2.267 | 4.600 | 4.333 | 1.633 | 1.433 | 2.700 | 3.700 | 1.600 | 1.900 | 1.100 | 1.667 | 4.100 | 4.133 | 2.100 | 2.667 | 2.667 | 1.033 | 2.000 | 1.700 | 2.600 | 2.233 |
| hist.modernize | task (light modernization) | no_archaism_left↑ | 0.667 | 0.467 | 0.600 | 0.767 | 0.333 | 0.100 | 0.200 | 0.367 | 0.067 | 0.267 | 0.633 | 0.667 | 0.467 | 0.400 | 0.567 | 0.500 | 0.333 | 0.200 | 0.300 | 0.300 | 0.467 | 0.500 |
| hist.modernize | task (light modernization) | archaisms_left_per_100w↓ | 0.916 | 1.427 | 1.288 | 0.429 | 2.057 | 4.494 | 1.919 | 1.174 | 4.208 | 2.255 | 0.957 | 1.228 | 1.988 | 1.787 | 1.195 | 1.229 | 2.846 | 4.363 | 1.319 | 3.852 | 1.537 | 1.897 |
| hist.modernize | task (light modernization) | unnecessary_changes↓ | 4.233 | 4.400 | 5.633 | 5.533 | 2.133 | 1.367 | 3.667 | 4.567 | 2.367 | 3.367 | 3.633 | 4.500 | 4.400 | 4.433 | 4.233 | 4.633 | 3.667 | 2.267 | 2.933 | 2.800 | 3.900 | 3.767 |
| hist.modernize | language quality | language_errors_per_100w↓ | 0.838 | 0.623 | 1.248 | 0.874 | 0.734 | 0.958 | 1.260 | 1.554 | 1.361 | 1.295 | 0.281 | 0.698 | 2.017 | 2.905 | 1.333 | 1.152 | 1.344 | 0.769 | 1.443 | 1.264 | 1.131 | 1.838 |
| hist.modernize | instruction adherence | length_ratio % | 96.7 | 96.7 | 100.0 | 50.0 | 56.7 | 60.0 | 3.3 | 30.0 | 46.7 | 60.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 96.7 | 10.0 | 100.0 | 73.3 | 100.0 |
| hist.modernize | instruction adherence | numbers_kept % | 93.3 | 96.7 | 90.0 | 90.0 | 100.0 | 100.0 | 96.7 | 100.0 | 100.0 | 100.0 | 96.7 | 100.0 | 96.7 | 96.7 | 100.0 | 96.7 | 96.7 | 96.7 | 76.7 | 96.7 | 96.7 | 96.7 |
| hist.modernize | instruction adherence | format valid % | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| hist.modernize | doing too little | copied_input | 0.000 | 0.033 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.033 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| hist.modernize | doing too little | changed_chars | 0.244 | 0.229 | 0.380 | 1.012 | 0.512 | 0.444 | 1.332 | 0.959 | 0.454 | 0.564 | 0.186 | 0.239 | 0.233 | 0.233 | 0.182 | 0.175 | 0.183 | 0.126 | 1.139 | 0.118 | 0.414 | 0.165 |
| sum.abstractive | factual fidelity | faithful↑ | 0.533 | 0.367 | 0.167 | 0.267 | 0.500 | 0.467 | 0.533 | 0.733 | 0.633 | 0.633 | 0.667 | 0.767 | 0.267 | 0.133 | 0.700 | 0.700 | 0.433 | 0.533 | 0.433 | 0.433 | 0.300 | incomplete |
| sum.abstractive | factual fidelity | hallucination_rate↓ | 0.072 | 0.092 | 0.153 | 0.148 | 0.077 | 0.091 | 0.087 | 0.041 | 0.077 | 0.068 | 0.053 | 0.035 | 0.176 | 0.221 | 0.052 | 0.037 | 0.109 | 0.074 | 0.103 | 0.100 | 0.116 | incomplete |
| sum.abstractive | factual fidelity | claim_precision↑ | 0.924 | 0.898 | 0.832 | 0.848 | 0.916 | 0.893 | 0.900 | 0.950 | 0.923 | 0.922 | 0.942 | 0.961 | 0.809 | 0.762 | 0.944 | 0.959 | 0.875 | 0.906 | 0.889 | 0.887 | 0.841 | incomplete |
| sum.abstractive | completeness | no_omission↑ | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.033 | 0.000 | 0.000 | 0.033 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.167 | incomplete |
| sum.abstractive | completeness | omissions↓ | 2.600 | 2.433 | 2.400 | 3.133 | 2.633 | 2.733 | 2.767 | 2.900 | 3.100 | 3.000 | 2.533 | 2.467 | 2.633 | 2.667 | 2.400 | 2.467 | 2.867 | 2.567 | 2.600 | 2.633 | 1.800 | incomplete |
| sum.abstractive | language quality | language_errors_per_100w↓ | 1.087 | 1.167 | 1.885 | 0.811 | 0.646 | 1.387 | 1.454 | 0.843 | 1.645 | 1.304 | 0.401 | 0.400 | 2.769 | 3.377 | 1.425 | 1.306 | 2.224 | 1.695 | 2.864 | 2.935 | 4.367 | incomplete |
| sum.abstractive | instruction adherence | output_language % | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| sum.abstractive | instruction adherence | sentences % | 93.3 | 90.0 | 100.0 | 93.3 | 100.0 | 96.7 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 96.7 | 93.3 | 100.0 | 100.0 | 96.7 | 100.0 | 100.0 | 100.0 | 86.7 | 90.0 |
| sum.abstractive | instruction adherence | format valid % | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| sum.abstractive | doing too little | words | 62.6 | 68.1 | 75.4 | 55.8 | 54.0 | 53.2 | 49.5 | 47.5 | 43.8 | 43.4 | 44.0 | 44.0 | 73.7 | 75.8 | 52.7 | 49.4 | 64.1 | 57.9 | 58.6 | 73.4 | 104.0 | 96.7 |

## Instruction adherence: format validity

Format-valid share of the main cases per task, and of the paired format variants (other renderings of the same cases).

| task | claude-haiku-5.5.medium | claude-haiku-5.5.none | command-a-plus.think | eurollm-22b.nothink | gemini-3.5-flash-lite.medium | gemini-3.5-flash-lite.minimal | gemma-4-26b-a4b.nothink | gemma-4-26b-a4b.think | gemma-4-31b.nothink | gemma-4-31b.think | gpt-6-luna.medium | gpt-6-luna.none | gpt-oss-120b.low | gpt-oss-120b.medium | mistral-5-nano.high | mistral-5-nano.low | qwen3-30b-a3b.nothink | qwen3.8-27b.nothink | qwen3.8-27b.think-low | qwen4-35b-a3b.nothink | qwen4-35b-a3b.think-high | qwen4-35b-a3b.think-low |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cls.period_estimate | 57.5 | 88.8 | 98.8 | 81.2 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 98.8 | 98.8 | 97.5 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 81.2 | 87.5 | 97.5 |
| corr.diacritics_restore | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 87.1 | 100.0 | 97.1 | 100.0 | 100.0 | 98.6 | 100.0 | 98.6 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 91.4 | 98.6 |
| corr.ocr_correct | 100.0 | 100.0 | 98.8 | 100.0 | 100.0 | 100.0 | 100.0 | 48.8 | 100.0 | 90.0 | 100.0 | 100.0 | 100.0 | 100.0 | 62.5 | 90.0 | 100.0 | 100.0 | 97.5 | 98.8 | 52.5 | 80.0 |
| corr.spelling_correct | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 98.3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 96.7 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| corr.whitespace_hyphenation | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 96.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| ext.ner | 93.3 | 33.3 | 61.7 | 45.0 | 96.7 | 75.0 | 88.3 | 95.0 | 98.3 | 100.0 | 91.7 | 73.3 | 61.7 | 66.7 | 91.7 | 91.7 | 20.0 | 80.0 | 91.7 | 83.3 | 86.7 | 90.0 |
| hist.modernize | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| morph.lemmatize | 86.7 | 61.7 | 83.3 | 63.3 | 96.7 | 90.0 | 68.3 | 95.0 | 93.3 | 98.3 | 98.3 | 93.3 | 71.7 | 96.7 | 100.0 | 98.3 | 85.0 | 76.7 | 93.3 | 86.7 | 58.3 | 83.3 |
| ret.grounded_answer | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| ret.relevance_classify | 85.0 | 12.5 | 72.5 | 72.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 30.0 | 0.0 | 0.0 | 15.0 | 65.0 | 65.0 | 47.5 | 0.0 | 0.0 | 27.5 | 0.0 | 10.0 | 7.5 |
| ret.relevant_span_highlight | 100.0 | 65.0 | 75.0 | 65.0 | 95.0 | 95.0 | 97.5 | 95.0 | 97.5 | 97.5 | 95.0 | 97.5 | 72.5 | 77.5 | 100.0 | 100.0 | 60.0 | 100.0 | 97.5 | 100.0 | 97.5 | 97.5 |
| ret.rerank | 100.0 | 80.0 | 92.5 | 7.5 | 72.5 | 22.5 | 37.5 | 92.5 | 35.0 | 97.5 | 52.5 | 5.0 | 12.5 | 100.0 | 72.5 | 47.5 | 0.0 | 47.5 | 97.5 | 2.5 | 37.5 | 72.5 |
| seg.reorder | 100.0 | 70.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 95.7 | 98.6 | 98.6 | 100.0 | 100.0 | 75.7 | 100.0 | 100.0 |
| sem.claim_verify | 0.0 | 11.1 | 4.4 | 0.0 | 8.9 | 2.2 | 6.7 | 24.4 | 20.0 | 28.9 | 0.0 | 2.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 24.4 | 0.0 | 0.0 | 0.0 | 0.0 |
| sum.abstractive | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| tr.translate | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| format variants (all) | 52.2 | 36.1 | 50.4 | 18.3 | 61.7 | 22.2 | 11.7 | 34.8 | 26.5 | 37.4 | 76.1 | 70.4 | 55.7 | 57.8 | 74.8 | 74.3 | 40.0 | 41.3 | 41.3 | 14.8 | 47.4 | 60.4 |

## Confidence intervals

### Per task

Half-width of the 95 % percentile bootstrap interval of the strict primary metric (1,000 resamples of the main cases, `primary_ci95` of the score results).

| task | metric | claude-haiku-5.5.medium | claude-haiku-5.5.none | command-a-plus.think | eurollm-22b.nothink | gemini-3.5-flash-lite.medium | gemini-3.5-flash-lite.minimal | gemma-4-26b-a4b.nothink | gemma-4-26b-a4b.think | gemma-4-31b.nothink | gemma-4-31b.think | gpt-6-luna.medium | gpt-6-luna.none | gpt-oss-120b.low | gpt-oss-120b.medium | mistral-5-nano.high | mistral-5-nano.low | qwen3-30b-a3b.nothink | qwen3.8-27b.nothink | qwen3.8-27b.think-low | qwen4-35b-a3b.nothink | qwen4-35b-a3b.think-high | qwen4-35b-a3b.think-low |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cls.period_estimate | accuracy | ±0.106 | ±0.100 | ±0.106 | ±0.100 | ±0.094 | ±0.106 | ±0.100 | ±0.106 | ±0.106 | ±0.100 | ±0.100 | ±0.100 | ±0.112 | ±0.106 | ±0.100 | ±0.112 | ±0.100 | ±0.113 | ±0.100 | ±0.106 | ±0.112 | ±0.112 |
| corr.diacritics_restore | word_acc | ±0.005 | ±0.009 | ±0.015 | ±0.018 | ±0.005 | ±0.014 | ±0.010 | ±0.082 | ±0.009 | ±0.045 | ±0.006 | ±0.007 | ±0.027 | ±0.015 | ±0.024 | ±0.008 | ±0.016 | ±0.011 | ±0.011 | ±0.011 | ±0.059 | ±0.019 |
| corr.ocr_correct | cer | ±0.004 | ±0.035 | ±0.020 | ±0.008 | ±0.004 | ±0.004 | ±0.006 | ±0.111 | ±0.004 | ±0.072 | ±0.003 | ±0.004 | ±0.014 | ±0.012 | ±0.114 | ±0.069 | ±0.009 | ±0.006 | ±0.033 | ±0.017 | ±0.115 | ±0.096 |
| corr.spelling_correct | edit_f05 | ±0.051 | ±0.069 | ±0.083 | ±0.100 | ±0.063 | ±0.061 | ±0.075 | ±0.073 | ±0.068 | ±0.059 | ±0.056 | ±0.075 | ±0.069 | ±0.073 | ±0.063 | ±0.057 | ±0.070 | ±0.072 | ±0.075 | ±0.074 | ±0.073 | ±0.061 |
| corr.whitespace_hyphenation | wer | ±0.004 | ±0.004 | ±0.010 | ±0.008 | ±0.004 | ±0.004 | ±0.003 | ±0.063 | ±0.002 | ±0.002 | ±0.004 | ±0.005 | ±0.010 | ±0.008 | ±0.006 | ±0.004 | ±0.009 | ±0.004 | ±0.007 | ±0.005 | ±0.004 | ±0.003 |
| ext.ner | ner_f1 | ±0.076 | ±0.178 | ±0.162 | ±0.000 | ±0.043 | ±0.150 | ±0.093 | ±0.076 | ±0.042 | ±0.062 | ±0.076 | ±0.159 | ±0.177 | ±0.162 | ±0.085 | ±0.085 | ±0.000 | ±0.106 | ±0.078 | ±0.112 | ±0.096 | ±0.076 |
| morph.lemmatize | lemma_acc | ±0.099 | ±0.121 | ±0.089 | ±0.064 | ±0.049 | ±0.086 | ±0.118 | ±0.058 | ±0.064 | ±0.031 | ±0.042 | ±0.042 | ±0.121 | ±0.041 | ±0.011 | ±0.025 | ±0.071 | ±0.095 | ±0.068 | ±0.074 | ±0.124 | ±0.098 |
| ret.grounded_answer | qa_score | ±0.067 | ±0.106 | ±0.078 | ±0.116 | ±0.037 | ±0.061 | ±0.047 | ±0.051 | ±0.039 | ±0.057 | ±0.056 | ±0.071 | ±0.054 | ±0.047 | ±0.058 | ±0.050 | ±0.099 | ±0.027 | ±0.059 | ±0.090 | ±0.090 | ±0.094 |
| ret.relevance_classify | macro_f1 | ±0.084 | ±0.119 | ±0.108 | ±0.089 | ±0.000 | ±0.000 | ±0.000 | ±0.000 | ±0.000 | ±0.174 | ±0.000 | ±0.000 | ±0.180 | ±0.115 | ±0.128 | ±0.139 | ±0.000 | ±0.000 | ±0.147 | ±0.000 | ±0.136 | ±0.102 |
| ret.relevant_span_highlight | span_f1 | ±0.049 | ±0.152 | ±0.144 | ±0.132 | ±0.088 | ±0.085 | ±0.082 | ±0.082 | ±0.068 | ±0.083 | ±0.088 | ±0.096 | ±0.147 | ±0.141 | ±0.046 | ±0.050 | ±0.160 | ±0.058 | ±0.073 | ±0.073 | ±0.070 | ±0.065 |
| ret.rerank | ndcg | ±0.000 | ±0.123 | ±0.086 | ±0.087 | ±0.138 | ±0.125 | ±0.150 | ±0.088 | ±0.150 | ±0.037 | ±0.150 | ±0.062 | ±0.100 | ±0.001 | ±0.126 | ±0.150 | ±0.000 | ±0.150 | ±0.037 | ±0.037 | ±0.150 | ±0.138 |
| seg.reorder | pairwise | ±0.049 | ±0.090 | ±0.063 | ±0.056 | ±0.052 | ±0.048 | ±0.052 | ±0.053 | ±0.055 | ±0.047 | ±0.048 | ±0.052 | ±0.053 | ±0.051 | ±0.066 | ±0.066 | ±0.060 | ±0.058 | ±0.052 | ±0.089 | ±0.057 | ±0.060 |
| sem.claim_verify | macro_f1 | ±0.000 | ±0.114 | ±0.083 | ±0.000 | ±0.089 | ±0.059 | ±0.095 | ±0.050 | ±0.069 | ±0.031 | ±0.000 | ±0.061 | ±0.000 | ±0.000 | ±0.000 | ±0.000 | ±0.000 | ±0.050 | ±0.000 | ±0.000 | ±0.000 | ±0.000 |
| tr.translate | chrf | ±2.021 | ±1.398 | ±1.355 | ±5.072 | ±1.387 | ±3.623 | ±1.431 | ±1.411 | ±1.380 | ±1.200 | ±1.184 | ±1.244 | ±2.387 | ±2.662 | ±1.411 | ±1.272 | ±1.463 | ±1.480 | ±1.717 | ±1.567 | ±1.960 | ±1.984 |

### Mean rank

Paired bootstrap (1000 resamples): every resample draws the main cases of each task with replacement, the same cases for all configurations, recomputes the strict primary metrics and the mean rank. *P(best)*: share of resamples with the lowest mean rank.

| config | mean rank | 95 % interval | P(best) |
|---|---:|---|---:|
| gemini-3.5-flash-lite.medium | 5.143 | 4.286 – 6.250 | 94.0 % |
| gemma-4-31b.think | 6.536 | 5.286 – 7.500 | 6.5 % |
| gemma-4-31b.nothink | 7.250 | 6.643 – 8.643 | 0.0 % |
| gpt-6-luna.medium | 7.571 | 7.107 – 8.929 | 0.0 % |
| claude-haiku-5.5.medium | 7.893 | 6.929 – 9.036 | 0.0 % |
| mistral-5-nano.high | 9.250 | 8.214 – 10.4 | 0.0 % |
| mistral-5-nano.low | 9.750 | 8.679 – 10.8 | 0.0 % |
| qwen3.8-27b.nothink | 9.964 | 9.071 – 11.2 | 0.0 % |
| qwen3.8-27b.think-low | 10.3 | 9.036 – 11.5 | 0.0 % |
| gemini-3.5-flash-lite.minimal | 10.4 | 9.179 – 11.7 | 0.0 % |
| gpt-6-luna.none | 10.7 | 9.571 – 11.6 | 0.0 % |
| gemma-4-26b-a4b.nothink | 11.2 | 10.2 – 12.4 | 0.0 % |
| qwen4-35b-a3b.think-low | 11.5 | 10.3 – 12.4 | 0.0 % |
| gemma-4-26b-a4b.think | 11.7 | 9.821 – 12.4 | 0.0 % |
| claude-haiku-5.5.none | 13.1 | 12.4 – 14.1 | 0.0 % |
| gpt-oss-120b.medium | 13.6 | 13.0 – 14.5 | 0.0 % |
| qwen4-35b-a3b.think-high | 14.0 | 12.8 – 15.0 | 0.0 % |
| command-a-plus.think | 14.9 | 13.9 – 15.4 | 0.0 % |
| qwen4-35b-a3b.nothink | 15.4 | 14.6 – 16.1 | 0.0 % |
| gpt-oss-120b.low | 16.4 | 15.5 – 17.1 | 0.0 % |
| eurollm-22b.nothink | 17.9 | 17.0 – 18.3 | 0.0 % |
| qwen3-30b-a3b.nothink | 18.5 | 18.0 – 18.9 | 0.0 % |

Share of resamples in which the row configuration has a better mean rank than the column configuration (the best eight). Values near 50 % mean the order of the two is not resolved; ≥ 95 % or ≤ 5 % is a clear difference.

| | gemini-3.5-flash-lite.medium | gemma-4-31b.think | gemma-4-31b.nothink | gpt-6-luna.medium | claude-haiku-5.5.medium | mistral-5-nano.high | mistral-5-nano.low | qwen3.8-27b.nothink |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gemini-3.5-flash-lite.medium | – | 93.5 | 99.8 | 99.9 | 100.0 | 100.0 | 100.0 | 100.0 |
| gemma-4-31b.think | 6.0 | – | 92.7 | 98.9 | 98.3 | 99.9 | 100.0 | 100.0 |
| gemma-4-31b.nothink | 0.2 | 6.5 | – | 72.4 | 69.7 | 98.1 | 99.8 | 99.8 |
| gpt-6-luna.medium | 0.1 | 0.8 | 26.2 | – | 49.6 | 95.0 | 99.4 | 99.9 |
| claude-haiku-5.5.medium | 0.0 | 1.6 | 29.3 | 48.3 | – | 94.7 | 98.5 | 99.8 |
| mistral-5-nano.high | 0.0 | 0.1 | 1.6 | 4.5 | 4.8 | – | 72.7 | 87.0 |
| mistral-5-nano.low | 0.0 | 0.0 | 0.1 | 0.6 | 1.2 | 26.0 | – | 70.9 |
| qwen3.8-27b.nothink | 0.0 | 0.0 | 0.1 | 0.1 | 0.2 | 11.8 | 27.8 | – |

## Quality versus generation cost

| config | mean rank | mean rank, gold tasks | GPUs | requests / hour | GPU-s / 1k req | $ / 1k req (API) | completion tok / req | on the Pareto front |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| gemini-3.5-flash-lite.medium | 5.143 | 3.125 | API | 26163.1 | – | 3.806 | 1476.6 |  |
| gemma-4-31b.think | 6.536 | 6.500 | 2 | 2850.8 | 2525.6 | – | 1718.6 | yes |
| gemma-4-31b.nothink | 7.250 | 6.250 | 1 | 15123.1 | 238.0 | – | 118.6 | yes |
| gpt-6-luna.medium | 7.571 | 3.500 | API | 28951.4 | – | 0.275 | 468.4 |  |
| claude-haiku-5.5.medium | 7.893 | 8.625 | API | 28827.2 | – | 0.440 | 773.4 |  |
| mistral-5-nano.high | 9.250 | 10.6 | API | 10344.2 | – | 0.454 | 2880.0 |  |
| mistral-5-nano.low | 9.750 | 10.4 | API | 21783.0 | – | 0.219 | 1316.4 |  |
| qwen3.8-27b.nothink | 9.964 | 10.8 | 1 | 20583.1 | 174.9 | – | 122.4 | yes |
| qwen3.8-27b.think-low | 10.3 | 11.7 | 1 | 2361.7 | 1524.3 | – | 1312.7 |  |
| gemini-3.5-flash-lite.minimal | 10.4 | 7.812 | API | 170487.0 | – | 0.426 | 124.6 |  |
| gpt-6-luna.none | 10.7 | 7.125 | API | 82494.5 | – | 0.098 | 115.5 |  |
| gemma-4-26b-a4b.nothink | 11.2 | 11.2 | 1 | 68281.0 | 52.7 | – | 127.4 | yes |
| qwen4-35b-a3b.think-low | 11.5 | 11.5 | 2 | 11194.8 | 643.2 | – | 1051.4 |  |
| gemma-4-26b-a4b.think | 11.7 | 14.1 | 1 | 2136.1 | 1685.3 | – | 3774.4 |  |
| claude-haiku-5.5.none | 13.1 | 12.4 | API | 101261.3 | – | 0.140 | 174.1 |  |
| gpt-oss-120b.medium | 13.6 | 16.6 | 1 | 10108.4 | 356.1 | – | 963.6 |  |
| qwen4-35b-a3b.think-high | 14.0 | 14.9 | 2 | 7463.0 | 964.8 | – | 1898.1 |  |
| command-a-plus.think | 14.9 | 17.2 | 2 | 1628.4 | 4421.5 | – | 1689.5 |  |
| qwen4-35b-a3b.nothink | 15.4 | 14.9 | 2 | 73056.8 | 98.6 | – | 129.3 |  |
| gpt-oss-120b.low | 16.4 | 17.9 | 1 | 30950.7 | 116.3 | – | 296.3 |  |
| eurollm-22b.nothink | 17.9 | 18.0 | 1 | 26776.6 | 134.4 | – | 128.8 |  |
| qwen3-30b-a3b.nothink | 18.5 | 18.0 | 1 | 48739.5 | 73.9 | – | 154.4 |  |

*Requests / hour*: completed requests per hour of one server (with its GPUs) at runner concurrency 128 on the benchmark mix; for hosted APIs at the configured client concurrency, limited by the provider. The Pareto front (mean rank vs GPU-s) covers the local configurations only.

