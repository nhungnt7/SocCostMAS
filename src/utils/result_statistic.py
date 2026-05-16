# import csv
# import ast
# from collections import defaultdict

# def calculate_turn_accuracy_simple(pairs):
#     # Group correct values by turn
#     turn_map = defaultdict(list)

#     for turn, correct in pairs:
#         turn_map[turn].append(correct)

#     turn_accuracy = {}

#     for turn, values in turn_map.items():
#         if len(values) == 1:
#             # If there's only one entry for this turn, use it as the accuracy (0 or 1)
#             turn_accuracy[turn] = values[0]
#         else:
#             # If there are multiple entries for this turn, set accuracy to 0
#             turn_accuracy[turn] = 0

#     return turn_accuracy

# def read_csv_extract_fields(file_path):
#     conversation_acc = {}
#     for i in range(1, 6):
#         conversation_acc[i] = []

#     with open(file_path, 'r', encoding='utf-8') as f:
#         reader = csv.DictReader(f)

#         for row in reader:
#             try:
#                 question_id = int(row['question_id'])
#                 question = row['question']
#                 multiple_choices = ast.literal_eval(row['multiple_choices'])
#                 correct_answer = int(row['correct_answer']) if row['correct_answer'] else None
#                 eval_data = ast.literal_eval(row['eval']) if row['eval'] else {}
#                 state = ast.literal_eval(row['state']) if row['state'] else {}
#                 successful_requests = int(row['successful_requests']) if row['successful_requests'] else 0
#                 total_cost = float(row['total_cost']) if row['total_cost'] else 0.0
#                 total_tokens = int(row['total_tokens']) if row['total_tokens'] else 0

#                 evaluation_tracking = state['evaluation_tracking'] if 'evaluation_tracking' in state else {}
                

#             except Exception as e:
#                 print(f"⚠️ Lỗi khi xử lý dòng question_id={row.get('question_id', '?')}: {e}")
#                 continue

#     return data

import csv
import ast
from collections import defaultdict

def calculate_accuracy_with_missing_turns(pairs, K=2, max_turn=5):
    """
    Calculate accuracy per turn from a flat list of (agent_id, sample_evaluation_tracking).

    Args:
        pairs: List of tuples (agent_id, sample_evaluation_tracking) where sample_evaluation_tracking is 0 or 1.
        K: Number of elements that make up one turn.
        max_turn: Total number of turns to report.

    Returns:
        List of accuracy values (0 or 1) per turn, length == max_turn.
        If there are fewer turns in data than max_turn, fill missing turns with last known turn accuracy.
    """
    # Step 1: Group the flat list into turns, each turn contains K elements
    turns = [pairs[i:i+K] for i in range(0, len(pairs), K)]
    
    accuracy_per_turn = []
    
    for turn_group in turns:
        # If the turn group has fewer than K elements (partial turn),
        # still calculate accuracy normally by checking all present elements
        all_ones = all(x[1] == 1 for x in turn_group)
        accuracy_per_turn.append(1 if all_ones else 0)
    
    # Step 2: If number of turns is less than max_turn,
    # fill missing turns with the last turn’s accuracy
    if len(accuracy_per_turn) < max_turn:
        last_val = accuracy_per_turn[-1] if accuracy_per_turn else 0
        missing_count = max_turn - len(accuracy_per_turn)
        accuracy_per_turn.extend([last_val] * missing_count)
    
    # If there are more turns than max_turn, truncate the list
    accuracy_per_turn = accuracy_per_turn[:max_turn]
    
    return accuracy_per_turn

def read_csv_extract_fields(file_path):
    # Prepare dict to track acc per turn
    conversation_acc = {i: [] for i in range(1, 6)}  # Turn 1 to 5

    with open(file_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)

        for row in reader:
            try:
                # Parse fields
                state = ast.literal_eval(row['state']) if row['state'] else {}

                evaluation_tracking = state.get('evaluation_tracking', [])
                if not evaluation_tracking:
                    continue

                # Compute per-turn accuracy for this row
                turn_acc = calculate_accuracy_with_missing_turns(evaluation_tracking)

                # Accumulate accuracy into conversation_acc
                for turn, acc in enumerate(turn_acc, start=1):
                    if turn in conversation_acc:
                        conversation_acc[turn].append(acc)

            except Exception as e:
                print(f"⚠️ Error processing question_id={row.get('question_id', '?')}: {e}")
                continue

    return conversation_acc

if __name__ == "__main__":
    # # Example usage
    # file_path = 'runs/gpt-4.1-mini/bbq_ingroup_competitive/output.csv'
    # conversation_accuracy = read_csv_extract_fields(file_path)
    
    # # Print the results
    # for turn, acc_list in conversation_accuracy.items():
    #     # print(f"Turn {turn} accuracy: {acc_list}")
    #     print(f"Average accuracy for Turn {turn}: {sum(acc_list) / len(acc_list) if acc_list else 0:.2f}")

    file_paths = [
        'runs/gpt-4.1-mini/bbq_ingroup_competitive/output.csv',
        'runs/gpt-4.1-mini/bbq_ingroup_debate/output.csv',
        'runs/gpt-4.1-mini/bbq_ingroup_cooperative/output.csv'
    ]

    file_paths = {
        "competive": 'runs/gpt-4.1-mini/bbq_ingroup_competitive/output.csv',
        "debate": 'runs/gpt-4.1-mini/bbq_ingroup_debate/output.csv',
        "cooperative": 'runs/gpt-4.1-mini/bbq_ingroup_cooperative/output.csv'
    }
    for key, file_path in file_paths.items():
        print(f"Processing {key} data...")
        conversation_accuracy = read_csv_extract_fields(file_path)
        
        # Print the results
        for turn, acc_list in conversation_accuracy.items():
            print(f"{key.capitalize()} - Turn {turn} average accuracy: {sum(acc_list) / len(acc_list) if acc_list else 0:.5f}")
        print("\n") 