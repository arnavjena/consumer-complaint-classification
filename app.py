import pandas as pd
import streamlit as st
from routing import clean, load, models, rank, splits

st.set_page_config(page_title="Complaint routing", page_icon="📨")
st.title("Which team should read this?")
st.write(
    "Try a fictional message. Leave out real names, account numbers and contact details."
)
examples = [
    "I paid off my student loan, but the servicer is still billing me for tuition payments.",
    "My credit report lists an account that I never opened. Please correct the entry.",
    "I sent a wire transfer last week and the recipient hasn't received the money.",
]
example = st.selectbox("Choose an example", examples)
message = st.text_area(
    "Complaint", example, height=140, max_chars=3000, key=str(examples.index(example))
)


@st.cache_resource
def fitted_model():
    row = pd.read_csv("reports/routing.csv").iloc[0]
    train, _, _ = splits(load("train"), load("test"))
    return models()[row.model].fit(train.message, train.label), row.cutoff


if st.button("Suggest a team", type="primary"):
    text = clean(message)
    if len(text.split()) < 5:
        st.warning("Manual review. Please provide a little more detail.")
    else:
        with st.spinner("Preparing the classifier locally…"):
            model, cut = fitted_model()
        first, second, gap = rank(model, [text])
        if gap[0] < cut:
            st.warning("Manual review. The message does not have a clear match.")
        else:
            st.success("Suggested team · " + first[0].replace("_", " ").title())
        if gap[0] >= 0:
            st.caption("Closest categories in order")
            st.write(
                " / ".join(x.replace("_", " ").title() for x in [first[0], second[0]])
            )
st.divider()
st.caption(
    "Seven product categories · Historical CFPB teaching sample · This demo does not submit a complaint."
)
