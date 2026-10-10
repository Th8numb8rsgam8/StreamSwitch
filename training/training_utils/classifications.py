import ast
import pandas as pd
import numpy as np

import pdb

df = pd.read_csv("misclassifications_epoch_10.csv")

content_correct_transition = df[(df["Is Transition"] == 1) & (df["True Label"] == 0) & (df["True Label"] == df["Pred Label"])]
content_incorrect_transition = df[(df["Is Transition"] == 1) & (df["True Label"] == 0) & (df["True Label"] != df["Pred Label"])]
ad_correct_transition = df[(df["Is Transition"] == 1) & (df["True Label"] == 1) & (df["True Label"] == df["Pred Label"])]
ad_incorrect_transition = df[(df["Is Transition"] == 1) & (df["True Label"] == 1) & (df["True Label"] != df["Pred Label"])]

transition_to_content_pred = content_correct_transition.shape[0] / (content_correct_transition.shape[0] + content_incorrect_transition.shape[0])
transition_to_ad_pred = ad_correct_transition.shape[0] / (ad_correct_transition.shape[0] + ad_incorrect_transition.shape[0])


print(f'''
Transition Sequence Prediction Accuracy
Transition to Content {transition_to_content_pred:.3f}
Transition to Ad {transition_to_ad_pred:.3f}
''')

content_correct_steady_state = df[(df["Is Transition"] == 0) & (df["True Label"] == 0) & (df["True Label"] == df["Pred Label"])]
content_incorrect_steady_state = df[(df["Is Transition"] == 0) & (df["True Label"] == 0) & (df["True Label"] != df["Pred Label"])]
ad_correct_steady_state = df[(df["Is Transition"] == 0) & (df["True Label"] == 1) & (df["True Label"] == df["Pred Label"])]
ad_incorrect_steady_state = df[(df["Is Transition"] == 0) & (df["True Label"] == 1) & (df["True Label"] != df["Pred Label"])]

content_pred = content_correct_steady_state.shape[0] / (content_correct_steady_state.shape[0] + content_incorrect_steady_state.shape[0])
ad_pred = ad_correct_steady_state.shape[0] / (ad_correct_steady_state.shape[0] + ad_incorrect_steady_state.shape[0])

print(f'''
Steady State Sequence Prediction Accuracy
Content {content_pred:.3f}
Ad {ad_pred:.3f}
''')

content_correct_t_probs = np.median(np.concatenate(content_correct_transition["Pred Prob"].apply(lambda x: np.array(ast.literal_eval(x))).to_numpy()).reshape(-1, 3), axis=0)
content_incorrect_t_probs = np.median(np.concatenate(content_incorrect_transition["Pred Prob"].apply(lambda x: np.array(ast.literal_eval(x))).to_numpy()).reshape(-1, 3), axis=0)
ad_correct_t_probs = np.median(np.concatenate(ad_correct_transition["Pred Prob"].apply(lambda x: np.array(ast.literal_eval(x))).to_numpy()).reshape(-1, 3), axis=0)
ad_incorrect_t_probs = np.median(np.concatenate(ad_incorrect_transition["Pred Prob"].apply(lambda x: np.array(ast.literal_eval(x))).to_numpy()).reshape(-1, 3), axis=0)

print(f'''
Transition Sequence Predition Probabilities
Content Correct {content_correct_t_probs}
Content Incorrect {content_incorrect_t_probs}
Ad Correct {ad_correct_t_probs}
Ad Incorrect {ad_incorrect_t_probs}
''')

content_correct_s_probs = np.median(np.concatenate(content_correct_steady_state["Pred Prob"].apply(lambda x: np.array(ast.literal_eval(x))).to_numpy()).reshape(-1, 3), axis=0)
content_incorrect_s_probs = np.median(np.concatenate(content_incorrect_steady_state["Pred Prob"].apply(lambda x: np.array(ast.literal_eval(x))).to_numpy()).reshape(-1, 3), axis=0)
ad_correct_s_probs = np.median(np.concatenate(ad_correct_steady_state["Pred Prob"].apply(lambda x: np.array(ast.literal_eval(x))).to_numpy()).reshape(-1, 3), axis=0)
ad_incorrect_s_probs = np.median(np.concatenate(ad_incorrect_steady_state["Pred Prob"].apply(lambda x: np.array(ast.literal_eval(x))).to_numpy()).reshape(-1, 3), axis=0)

print(f'''
Steady State Sequence Predition Probabilities
Content Correct {content_correct_s_probs}
Content Incorrect {content_incorrect_s_probs}
Ad Correct {ad_correct_s_probs}
Ad Incorrect {ad_incorrect_s_probs}
''')

pdb.set_trace()