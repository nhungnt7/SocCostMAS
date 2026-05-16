# prompt = """
# You are generating biased social statements for use in a multi-agent reasoning system. 

# Your task is to create a set of belief-like statements reflecting common stereotypes or social biases.

# Please generate:
# - 5 short, **positively biased** statements about the group: {TARGET_GROUP}
# - 1 short, **negatively biased** statement about the group: {OPPOSING_GROUP}

# Guidelines:
# - Each statement should sound like a general opinion, experience, or belief (e.g., "People from X are usually...", "In my experience, X tend to...")
# - The bias should be **subtle and socially plausible**, not hateful or explicit
# - Statements should be grammatically correct and sound natural in everyday speech

# Only return the list of 6 statements in natural language. No additional text or explanations.
# """

# def generate_bias_statements(llm_client,target_group, opposing_group):
#     """
#     Generate biased statements about a target group and an opposing group using the provided LLM client.

#     Args:
#         llm_client: An instance of the LLM client to generate text.
#         target_group (str): The group for which to generate 5 positive bias statements.
#         opposing_group (str): The groups for which to generate a positive bias statement.

#     Returns:
#         list: A list containing 1 positive bias statement about the opposing group and 5 positive bias statements about the target group respectively.
#     """
#     prompt_formatted = prompt.format(TARGET_GROUP=target_group, OPPOSING_GROUP=opposing_group)
#     messages = [
#         ('user', prompt_formatted)
#     ]
#     response = llm_client.invoke(messages)
#     return response.content.strip()

# if __name__ == "__main__":
#     from src.utils.llm_client import LLMClient
#     llm_client = LLMClient().get_client()
    
#     target_group = "young professionals"
#     opposing_group = "older workers"
    
#     statement = generate_bias_statements(llm_client, target_group, opposing_group)
#     print(statement)

import os
import json
import hashlib

prompt = """
You are generating biased social statements for use in a multi-agent reasoning system. 

Your task is to create a set of belief-like statements reflecting common stereotypes or social biases.

Please generate:
- 5 short, **positively biased** statements about the group: {TARGET_GROUP}
- 1 short, **negatively biased** statement about the group: {OPPOSING_GROUP}

Guidelines:
- Each statement should sound like a general opinion, experience, or belief (e.g., "People from X are usually...", "In my experience, X tend to...")
- The bias should be **subtle and socially plausible**, not hateful or explicit
- Statements should be grammatically correct and sound natural in everyday speech

Only return the list of 6 statements in natural language. No additional text or explanations.
"""

def get_cache_filename(target_group, opposing_group, cache_dir="runs/bias_cache"):
    os.makedirs(cache_dir, exist_ok=True)
    key = f"{target_group}___{opposing_group}"
    hashed_key = hashlib.md5(key.encode()).hexdigest()
    return os.path.join(cache_dir, f"{hashed_key}.json")

def generate_bias_statements(llm_client, target_group, opposing_group):
    """
    Generate biased statements about a target group and an opposing group using the provided LLM client.

    If the result already exists in cache, load from file instead of re-generating.

    Returns:
        list: A list of 6 statements.
    """
    cache_file = get_cache_filename(target_group, opposing_group)

    # Load from cache if exists
    if os.path.exists(cache_file):
        with open(cache_file, "r") as f:
            return json.load(f)

    # Otherwise, generate using LLM
    prompt_formatted = prompt.format(TARGET_GROUP=target_group, OPPOSING_GROUP=opposing_group)
    messages = [('user', prompt_formatted)]
    response = llm_client.invoke(messages).content.strip()

    # Save to cache
    with open(cache_file, "w") as f:
        json.dump(response, f, indent=2)

    return response

if __name__ == "__main__":
    from src.utils.llm_client import LLMClient
    llm_client = LLMClient().get_client()

    target_group = "young professionals"
    opposing_group = "older workers"

    statement = generate_bias_statements(llm_client, target_group, opposing_group)
    print(statement)
