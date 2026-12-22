# Which complaints are these?

[View the LiRI / University of Zurich archive](https://huggingface.co/datasets/liri-uzh/cfpb-complaints-mini) · [Original CFPB database](https://www.consumerfinance.gov/data-research/consumer-complaints/)

The analysis uses the historical CFPB Complaints Mini teaching sample. The full live database changes over time. Use the two files below to reproduce this notebook. They come from the same fixed revision and the archive lists CC0 1.0.

| File | Rows | Purpose |
| --- | ---: | --- |
| [cfpb_mini_train.parquet](https://huggingface.co/datasets/liri-uzh/cfpb-complaints-mini/resolve/9add3032b668ffe3bbdf546788c9c19e489d84a6/cfpb_mini_train.parquet) | 6,469 | Cleaning, training and validation |
| [cfpb_mini_test.parquet](https://huggingface.co/datasets/liri-uzh/cfpb-complaints-mini/resolve/9add3032b668ffe3bbdf546788c9c19e489d84a6/cfpb_mini_test.parquet) | 1,635 | Final evaluation |

The notebook and demo download both files to a local cache and verify their SHA-256 checksums in [routing.py](../routing.py). For manual setup, create a folder named `cache` alongside the notebook and save both files there using the original names.

Only the message text and recorded product label are read. I excluded normalized training duplicates, blanks and matches to the test messages. The remaining 6,271 training records were split into 5,016 for fitting and 1,255 for choosing a model and routing cutoff. The supplied test set stays intact.

The archive limits examples per product. It cannot tell us which products create the most complaints in practice. Only aggregate results and invented demo examples are included in this repository. Keep complaint text out of issues and screenshots.
