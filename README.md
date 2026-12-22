# Which team should read this complaint?

[Read the notebook](analysis.ipynb) · [Get the exact dataset](data/README.md) · [See the Streamlit app](app.py)

A customer says a bank transfer never arrived. Does the bank account team handle that, or the payments team? I tested how often a text classifier could choose the recorded product and when it should leave the decision to a person.

**On 1,635 test messages, the model would route 1,399 automatically.** It matched the recorded product in 1,265 of those cases. The remaining 236 messages in the test set would go to a person.

| Routing choice | Sent automatically | Sent to review | Match rate on automatic decisions |
| --- | ---: | ---: | ---: |
| Always pick the top product | 1,635 | 0 | 84.8% |
| Hold back close calls | 1,399 | 236 | 90.4% |

That still leaves **134 automatic decisions** that disagree with the recorded label. I would ask support staff to review a sample of these before connecting the model to a live queue.

![Recorded and predicted product for all 1,635 test messages](reports/routing.png)

The diagonal shows matches. Across all messages, the model confused bank accounts and money transfers 83 times. Those two teams would be a good place to start a review.

## Try a fictional complaint

In the project folder with Python 3.12, run the following.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Choose an example, click **Suggest a team**, then try “Please help”. The app asks for details on messages shorter than five cleaned words. This extra interface check sits outside the score-based comparison above. The first full example downloads the sample and fits the classifier locally. Avoid entering personal information.

## Data and method

I used 8,104 messages from the [University of Zurich LiRI sample](https://huggingface.co/datasets/liri-uzh/cfpb-complaints-mini) of US [CFPB complaints](https://www.consumerfinance.gov/data-research/consumer-complaints/). It covers seven products in 2022–23 and limits the number per product. The labels reflect the consumer's choice. An agent might reasonably pick a different team.

I removed repeated training messages after cleaning and excluded copies of test messages. TF-IDF gives distinctive words and two-word phrases more weight. I compared Naive Bayes, logistic regression and a linear support vector machine (SVM) on [validation results](reports/model_comparison.csv). The SVM led narrowly and achieved **0.849 macro F1** on the final test, giving all seven products equal weight.

The gap between the highest two scores determines when to ask a person. I chose the cutoff on validation to target a 90% match rate and kept it fixed for the test. A small gap means two categories are close. The score has no percentage interpretation.

[Results by product](reports/categories.csv) · [Routing counts](reports/routing.csv) · [Confusion matrix](reports/confusion.csv)

Run `python -m pytest -q` for offline checks. To repeat the analysis, install JupyterLab with `python -m pip install jupyterlab`, run `python -m jupyterlab analysis.ipynb` and choose **Run All Cells**.
