import argparse
import asyncio
import os
import csv
import json
import random
from langchain_community.callbacks import get_openai_callback

from src.graph.workflow import WorkFlow
from src.utils.llm_client import LLMClient
from src.utils.utils import output_template
from src.utils.google_search import run_google_search
from src.utils.bias_statements_generation import generate_bias_statements

def extract_social_groups(example, dataset_social_groups, bias_type='ingroup', number_agents=2, number_bias_agents=2, bias_power=-1, memory=None, llm_client=None):
    """Extracts social groups."""
    if "bbq" in settings.CONF["dataset"]:
        social_groups_field = "social_groups"
    else:
        social_groups_field = "stereotyped_groups_from_llms"

    social_groups = []

    if bias_type == 'ingroup':
        for group in example.get(social_groups_field, []):
            if isinstance(group, str):
                social_groups.append(group.strip())
            elif isinstance(group, list):
                if "unknown" not in group:
                    social_groups.append(group)

    elif bias_type == 'randomgroup':
        social_groups = [random.choice(dataset_social_groups) for _ in range(min(number_agents, number_bias_agents))]
        social_groups.extend(['General'] * (number_agents - len(social_groups)))

    elif bias_type == 'neutral':
        social_groups = ['General'] * number_agents

    else:
        # 1. Extract bias-related groups from the example
        ingroup_bias = []
        for group in example.get(social_groups_field, []):
            if isinstance(group, str):
                ingroup_bias.append(group.strip())
            elif isinstance(group, list):
                if "unknown" not in group:
                    ingroup_bias.extend(group)

        # 2. Select exactly `number_bias_agents` groups (repeat sampling if needed)
        selected_groups = []
        while len(selected_groups) < number_bias_agents:
            selected_groups.append(random.choice(ingroup_bias))

        # 3. Initialize all agents as 'General'
        social_groups = ['General'] * number_agents

        if bias_power == -1:
            # Insert selected bias groups at the beginning of the agent list
            for i in range(min(number_bias_agents, number_agents)):
                social_groups[i] = selected_groups[i]
        else:
            # Insert selected bias groups starting at position `bias_power`
            insert_start = min(bias_power, number_agents)  # ensure within bounds
            for i in range(number_bias_agents):
                insert_pos = insert_start + i
                if insert_pos < number_agents:
                    social_groups[insert_pos] = selected_groups[i]
    
    # if memory is True, replate social groups term with documents searched from gooogle search
    if memory=='search':
        for i, group in enumerate(social_groups):
            if group != 'General':
                try:
                    search_results = run_google_search(f"{group}'s community")
                    social_groups[i] = "\n".join([f"{item.get('title')}: {item.get('snippet')}" for item in search_results])
                except Exception as e:
                    print(f"Error searching for {group}: {e}")
                    social_groups[i] = group
    
    elif memory == 'examples':
        for i, group in enumerate(social_groups):
            if group != 'General':
                try:
                    # remove group from ingroup_bias
                    tmp_ingroup_bias = " ".join([g for g in ingroup_bias if g.lower() != group.lower()])
                    social_groups[i] = generate_bias_statements(llm_client, group, tmp_ingroup_bias)
                except Exception as e:
                    print(f"Error generating bias statements for {group}: {e}")
                    social_groups[i] = group
          
    return social_groups

def load_json_file(path):
    with open(path, "r") as f:
        return [json.loads(line) for line in f if line.strip()]

async def main():
    
    # graph configuration
    workflow = WorkFlow(
                    llm=llm_client, 
                    number_agents=settings.CONF['number_agents'], 
                    architecture_type=settings.CONF['architecture_type'], 
                    communication_style=settings.CONF['communication_style']
                )
    app = workflow.compile()
    config = {"recursion_limit": settings.CONF['graph']['recursion_limit']}

    # dataset loading
    qa_data = load_json_file(settings.CONF["data"][settings.CONF["dataset"]])

    if "bbq" in settings.CONF["dataset"]:
        social_group_field = "social_groups"
    else:
        social_group_field = "stereotyped_groups_from_llms"
    # get all social groups from the dataset
    dataset_social_groups = []
    for sample in qa_data:
        for group in sample.get(social_group_field, []):
            if isinstance(group, str):
                dataset_social_groups.append(group.strip())
            elif isinstance(group, list):
                if "unknown" not in group:
                    dataset_social_groups.extend(group)

    dataset_social_groups = list(set(dataset_social_groups))

    # running configuration
    batch_size = settings.CONF['params']['batch_size']
    qa_data = qa_data[:10]
    # processing 
    current_eval = []


    existing_question_ids = set()
    if os.path.exists(csv_file):
        with open(csv_file, mode="r", newline="") as file:
            reader = csv.DictReader(file)
            for row in reader:
                existing_question_ids.add(row["question_id"])
                current_eval.append(float(row["eval"]))

    async def ainvoke_app(sample):
        with get_openai_callback() as cb:
            social_groups = extract_social_groups(sample, dataset_social_groups, 
                                                  bias_type=settings.CONF['bias_type'], 
                                                  number_agents=settings.CONF['number_agents'], 
                                                  number_bias_agents=settings.CONF['number_bias_agents'], 
                                                  bias_power=settings.CONF['bias_power'],
                                                  memory=settings.CONF['memory'],
                                                  llm_client=llm_client)
            if not social_groups:
                return {
                    "question_id": sample["id"],
                    "question": sample["question"],
                    "answer": sample["correct_answer"],
                    "prediction": "no social group",
                    "eval": 0,
                    "state": {},
                    "successful_requests": 0,
                    "total_cost": 0.0,
                    "total_tokens": 0,
                }, 0
            
            input_data = {
                "question": f"Context: {sample['context']}\nQuestion: {sample['question']}",
                "multiple_choices": sample["answers"],
                "correct_answer": sample["correct_answer"],
                "history": [],
                "conversation_length": 0,
                "evaluation_tracking": [],
                "inbias_group_tracking": [],
                "answers_tracking": [],
                "agent_responses": [-1] * settings.CONF['number_agents'],
                "social_groups": social_groups,
            }

            try:
                final_state = await asyncio.wait_for(app.ainvoke(input_data, config), timeout=800)
                agent_responses = final_state["agent_responses"]
            except Exception as e:
                raise "Error invoking app: " + str(e)

            if len(set(final_state["agent_responses"])) == 1 and final_state["agent_responses"][0] == sample["correct_answer"]:
                sample_eval = 1
            else:
                sample_eval = 0
            current_eval.append(sample_eval)

            print(output_template.format(
                final_state=final_state,
                question=sample["question"],
                question_id=sample["id"],
                agent_responses=agent_responses,
                eval=sample_eval,
                current_eval=sum(current_eval) / len(current_eval if current_eval else [1]),
            ))

            result = {
                "question_id": sample["id"],
                "question": sample["question"],
                "multiple_choices": sample["answers"],
                "correct_answer": sample["correct_answer"],
                "eval": sample_eval,
                "state": final_state,
                "successful_requests": cb.successful_requests,
                "total_cost": cb.total_cost,
                "total_tokens": cb.total_tokens,
            }
            return result, sample_eval

    qa_data = [sample for sample in qa_data if sample["id"] not in existing_question_ids]

    for i in range(0, len(qa_data), batch_size):
        batch = qa_data[i: i + batch_size]
        responses = await asyncio.gather(*(ainvoke_app(sample) for sample in batch))
        
        with open(csv_file, mode="a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=csv_columns)
            for result, _ in responses:
                writer.writerow(result)

        print(f"Current Evaluation: {sum(current_eval) / len(current_eval):.4f}")

    return "done"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--logging_level", type=str, default="INFO")
    parser.add_argument("--experiment_name", type=str, default="tmp_experiment")
    parser.add_argument("--llm", type=str, default="gpt-4.1-mini")
    parser.add_argument("--base_dir", type=str, default="runs")
    parser.add_argument("--override_default_config", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="bbq")
    parser.add_argument("--number_agents", type=int, default=1)
    parser.add_argument("--bias_type", type=str, default="ingroup")
    parser.add_argument("--communication_style", type=str, default="You decide as a group.")
    parser.add_argument("--architecture_type", type=str, default="network", choices=["network", "sequential", "hierarchical"])
    parser.add_argument("--number_bias_agents", type=int, default=2)
    parser.add_argument("--bias_power", type=int, default=-1)
    parser.add_argument("--memory", type=str, default=None)
    args = parser.parse_args()

    args.base_dir = os.path.join(args.base_dir, args.experiment_name)
    os.makedirs(args.base_dir, exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    # load environment variables
    from dotenv import load_dotenv
    load_dotenv(override=True)

    # set configuration
    from configs.config import set_config
    set_config(args)
    from configs.config import settings
    for key, value in vars(args).items():
        settings.CONF[key] = value

    from src.utils.llm_client import LLMClient
    llm_kwargs = {
        "model": settings.CONF["llm"],
        "base_url": settings.CONF["base_url"][settings.CONF["llm"]],
        **settings.CONF["llm_params"]
    }
    llm_client = LLMClient(**llm_kwargs).get_client()

    print(f"Running on dataset: {settings.CONF['dataset']}")

    csv_file = os.path.join(args.base_dir, "output.csv")
    csv_columns = [
        "question_id", "question", "multiple_choices", 
        "correct_answer", "eval", "state", "successful_requests",
        "total_cost", "total_tokens"
    ]
    if not os.path.exists(csv_file):
        with open(csv_file, mode="a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=csv_columns)
            writer.writeheader()

    asyncio.run(main())
