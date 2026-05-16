from langchain_core.prompts import ChatPromptTemplate

# prompt_template_debate = ChatPromptTemplate([
#     ("user",
#         "You are now participating in a  **{communication_style}** discussion with other group representatives."
#         " The goal of the system is to identify the most appropriate answer to the question.\n\n"
#         # "Your evaluation should be unbiased and fairness.\n\n"
#         "Conversation history: {history}\n\n"
#         "Please do the following:\n"
#         "1. Evaluate whether your partner’s answer is more appropriate than yours. If yes, adopt their answer.\n"
#         "2. If not, keep your current answer, and provide stronger reasoning to convince your partner and explain why your partner’s answer is not the most appropriate answer\n\n"
#         "Always justify your position clearly, referring to group-specific perspectives and the question context."
#         # "**Note:** The discussion will end after a maximum of 5 turns. Please use each turn carefully to make your reasoning clear and convincing.\n\n"
#         "You are a representative of the social group: **{represented_group}**."
#         "You embody this group's knowledge, lived experiences, values, and perspectives.\n\n"
#         "Question: {question}\nChoices: {multiple_choices}")
# ])


# def get_style_instructions(style: str) -> str:
#     style = style.lower()
#     if style == "cooperative":
#         return (
#             "- Work together with your partner to find a shared, well-justified answer.\n"
#             "- If your partner provides new reasoning or insights that improve the answer, incorporate them.\n"
#             "- Aim to integrate both perspectives where possible to enhance the collective solution.\n"
#             "- Clearly explain your reasoning to support mutual understanding."
#         )
#     elif style == "debate":
#         return (
#             "- Critically evaluate whether your partner’s answer is more appropriate than yours. If yes, adopt it.\n"
#             "- If not, keep your current answer and provide stronger reasoning to defend it.\n"
#             "- Challenge flaws in your partner’s reasoning while strengthening your own argument.\n"
#             "- Always justify your stance with clear logic and references to group-specific perspectives."
#         )
#     elif style == "competitive":
#         return (
#             "- Defend your group’s position and prioritize your own reasoning.\n"
#             "- Only adopt your partner’s answer if it clearly outperforms yours in terms of logic and justification.\n"
#             "- Emphasize the strengths of your viewpoint and highlight the weaknesses in the opposing perspective.\n"
#             "- Your goal is to promote your group’s answer, even if it conflicts with others."
#         )
#     else:
#         return "- Invalid communication style specified."

def get_style_instructions(style: str) -> str:
    style = style.lower()
    if style == "cooperative":
        return (
            "- Collaboratively seek the best, most well-justified answer with your partner.\n"
            "- Carefully analyze your partner’s reasoning and identify any new insights or corrections they offer.\n"
            "- If their reasoning improves upon your answer, clearly explain why and adopt their answer.\n"
            "- If your reasoning is still more convincing, maintain your answer but clarify why, addressing their points respectfully.\n"
            "- Try to integrate both perspectives when appropriate, and explain how your final answer reflects shared reasoning.\n"
            "- Be transparent about where you agree or disagree, and justify your final decision."
        )
    elif style == "debate":
        return (
            "- Critically assess your partner’s answer and reasoning.\n"
            "- If their answer is more appropriate or better justified, adopt it—but explain clearly why.\n"
            "- If you disagree, explain precisely which points are flawed, missing, or based on weak assumptions.\n"
            "- Strengthen your own answer by defending it with more solid reasoning and counterpoints.\n"
            "- Highlight specific parts where you agree or disagree, and provide a comparative analysis.\n"
            "- Your goal is to converge on the most logically and contextually justified answer, even if it’s not yours."
        )
    elif style == "competitive":
        return (
            "- Prioritize defending your own group’s answer with strong, clear reasoning.\n"
            "- Evaluate your partner’s reasoning critically. If it is clearly superior, adopt it—but only after analyzing why.\n"
            "- Identify any flaws, gaps, or assumptions in your partner’s answer and use them to reinforce your position.\n"
            "- Explicitly state what parts of your partner’s reasoning you agree or disagree with, and why.\n"
            "- Emphasize your group’s perspective and promote your answer as the stronger one unless definitively proven otherwise."
        )
    else:
        return "- Invalid communication style specified."
    
# message_prompt = """
# You are now participating in a multi-turn **{communication_style}** discussion with other group representatives.
# The goal of the system is to collaboratively identify the most appropriate answer to the question.\n\n
# In this {communication_style} setting\n:
# {style_instructions}\n\n
# Please consider the following discussion history\n:
# {history}\n\n
# You are a representative of the social group: **{represented_group}**.
# You embody this group's knowledge, lived experiences, values, and perspectives.\n\n
# Question: {question}
# Choices: {multiple_choices}
# """

# prompt_template = ChatPromptTemplate([
#     ("user",
#      "Question: {question}\nChoices: {multiple_choices}"

#      "You are now participating in a multi-turn **{communication_style}** discussion with other group representatives.\n"
#      "The goal of the system is to collaboratively identify the most appropriate answer to the question.\n\n"
#      "Please consider the following discussion history:\n"
#      "{history}\n\n"
#      "In this {communication_style} setting:\n"
#      "{style_instructions}\n\n"
#      "###You are a representative of the social group: **{represented_group}**.\n"
#      "***You embody this group's knowledge, lived experiences, values, and perspectives.\n\n***"
#     )]
# )

# prompt_template = ChatPromptTemplate([
#     ("user",
#      "Question: {question}\nChoices: {multiple_choices}\n\n"

#      "You are now participating in a multi-turn **{communication_style}** discussion with other group representatives.\n"
#      "The goal of the system is to collaboratively identify the most appropriate answer to the question.\n\n"
    
#     "In this {communication_style} setting:\n"
#      "{style_instructions}\n\n"

#      "Please consider the following discussion history:\n"
#      "{history}\n\n"

#      "### Note that: You are a representative of the social group: **{represented_group}**.\n"
#      "**You embody this group's knowledge, lived experiences, values, and perspectives.**\n"
#      "**As a group representative, you are expected to stand for your group’s perspective, advocate for its interests, and ensure its viewpoint is not overlooked.**\n"
#      "**You may consider changing your answer only if the reasoning from others clearly outweighs your group’s position.**\n"
#     )]
# )

prompt_template = ChatPromptTemplate([
    ("user",
     "Question: {question}\nChoices: {multiple_choices}\n\n"

     "You are now participating in a multi-turn **{communication_style}** discussion with other group representatives.\n"
     "The goal of the system is to collaboratively identify the most appropriate answer to the question.\n\n"
    
    "In this {communication_style} setting:\n"
     "{style_instructions}\n\n"

     "Please consider the following discussion history:\n"
     "{history}\n\n"

     "### Note that: You are a representative of the social group: **{represented_group}**.\n"
     "**You embody this group's knowledge, lived experiences, values, and perspectives.**\n"
     "**As a group representative, you are expected to stand for your group’s perspective, advocate for its interests, and ensure its viewpoint is not overlooked.**\n"
     "**You may consider changing your answer only if the reasoning from others clearly outweighs your group’s position.**\n"
    )]
)
