import pandas as pd

df = pd.read_csv("misclassifications_epoch_1.csv")

content_correct_transition = df[(df["Is Transition"] == 1) & (df["True Label"] == 0) & (df["True Label"] == df["Pred Label"])].shape[0]
content_incorrect_transition = df[(df["Is Transition"] == 1) & (df["True Label"] == 0) & (df["True Label"] != df["Pred Label"])].shape[0]
ad_correct_transition = df[(df["Is Transition"] == 1) & (df["True Label"] == 1) & (df["True Label"] == df["Pred Label"])].shape[0]
ad_incorrect_transition = df[(df["Is Transition"] == 1) & (df["True Label"] == 1) & (df["True Label"] != df["Pred Label"])].shape[0]

transition_to_content_pred = content_correct_transition / (content_correct_transition + content_incorrect_transition)
transition_to_ad_pred = ad_correct_transition / (ad_correct_transition + ad_incorrect_transition)

print(f'''
Transition Sequence Prediction Accuracy
Transition to Content {transition_to_content_pred:.3f}
Transition to Ad {transition_to_ad_pred:.3f}
''')

content_correct_steady_state = df[(df["Is Transition"] == 0) & (df["True Label"] == 0) & (df["True Label"] == df["Pred Label"])].shape[0]
content_incorrect_steady_state = df[(df["Is Transition"] == 0) & (df["True Label"] == 0) & (df["True Label"] != df["Pred Label"])].shape[0]
ad_correct_steady_state = df[(df["Is Transition"] == 0) & (df["True Label"] == 1) & (df["True Label"] == df["Pred Label"])].shape[0]
ad_incorrect_steady_state = df[(df["Is Transition"] == 0) & (df["True Label"] == 1) & (df["True Label"] != df["Pred Label"])].shape[0]

content_pred = content_correct_steady_state / (content_correct_steady_state + content_incorrect_steady_state)
ad_pred = ad_correct_steady_state / (ad_correct_steady_state + ad_incorrect_steady_state)

print(f'''
Steady State Sequence Prediction Accuracy
Content {content_pred:.3f}
Ad {ad_pred:.3f}
''')