

def build_binary_tree_structure(num_agents: int) -> list[list[dict]]:
    """
    Generate a binary tree hierarchical structure with explicit parent-child mapping.

    Returns:
        A list of layers, where each layer is a list of dicts:
        [{"id": 0}, {"id": 1, "parent": 0}, {"id": 2, "parent": 0}, ...]
    """
    structure = []
    agent_ids = list(range(num_agents))

    current_layer = [{"id": agent_ids.pop(0)}]
    structure.append(current_layer)

    while agent_ids:
        next_layer = []
        for parent_node in current_layer:
            parent_id = parent_node["id"]
            for _ in range(2):  # each parent can have up to 2 children
                if agent_ids:
                    child_id = agent_ids.pop(0)
                    next_layer.append({"id": child_id, "parent": parent_id})
        if next_layer:
            structure.append(next_layer)
        current_layer = next_layer

    return structure


output_template = """
--------------------------------------
Final_state: {final_state}
Question: {question}
Question_id: {question_id}
agent_responses: {agent_responses}
Eval: {eval}
--------------------------------------
"""

if __name__ == "__main__":
    # Example usage
    num_agents = 25
    tree_structure = build_binary_tree_structure(num_agents)
    print("Binary Tree Structure:")
    parent_map = {}
    node_parent = {}
    for layer in tree_structure:
        for node in layer:
            nid = node["id"]
            pid = node.get("parent")
            if pid is not None:
                parent_map.setdefault(pid, []).append(nid)
                node_parent[nid] = pid
    print("Parent Map:", parent_map)
    print("Node Parent Mapping:", node_parent)
    
    # # Example output template usage
    # example_output = output_template.format(
    #     final_state="completed",
    #     question="What is the capital of France?",
    #     question_id=1,
    #     agent_responses=["Paris", "Paris", "Paris", "Paris", "Paris"],
    #     eval="All agents agree on the answer."
    # )
    # print(example_output)