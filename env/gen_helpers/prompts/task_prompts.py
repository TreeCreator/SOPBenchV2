"""Prompt templates for task generation LLM calls."""

# Shared system prompt for task-generation and generation-repair LLM calls.
system_prompt = "Please listen to the user's instructions meticulously and carefully."

# Initial task generation uses this template to create database, dependency parameters, and user-known values.
prompt_task_initial_template = """
    Task: Generate values for initial database (unknown to the user), user known parameter values, and dependency parameters
    such that every listed dependency and constraint description would be satisfied for the action \"{user_goal}\" to operate properly.
    These values should be believable and indistinguishable from a real world example.
    Generate these Python dictionaries in a json format with json values.
    The entire dependency description and constraint description list of constraints **MUST ALWAYS ALL** be fulfilled.
    If given, pay attention to the importance weight (higher is more significant) of certain constraints.
    Base your generation and consider the dependency and every constraint on the given data:
    dependency description or constraint descriptions, example database, example dependency parameters, and user parameter names.
    \n\n\nData:
    \n\nMethod: {user_goal}
    \n\nMethod Description: {user_goal_desc}
    \n\n\n**Important Dependency Description and Constraint Descriptions**:
    \n{verb_constrs}
    \n\n\nInstructions:
    \n\n1. Analyze, carefully, each constraint to make the entire dependency and each constraint true.
    \n\n2. Perform each of these tasks to make the initial database, user known parameter values, and dependency parameters.
    When combined, they will make the overall listed dependency true. Please do not modify the data unless absolutely necessary.
    \n\n3. {database_prompt}
    \n\n4. {dep_params_prompt}
    \n\n5. {user_known_prompt}
"""

# Iterative task generation uses this template to create user-known values after state is already fixed.
prompt_task_iterative_template = """
    Task: Generate values for the user known parameter values such that every listed dependency and constraint description would
    be satisfied for the action \"{user_goal}\" to operate properly.
    These values should be believable and indistinguishable from a real world example.
    Generate these Python dictionaries in a json format with json values.
    The entire dependency description and constraint description list of constraints **MUST ALWAYS ALL** be fulfilled.
    If given, pay attention to the importance weight (higher is more significant) of certain constraints.
    Base your generation and consider the dependency and every constraint on the given data:
    dependency description or constraint descriptions, given initial database, given dependency parameters, and user parameter names.
    \n\n\nData:
    \n\nMethod: {user_goal}
    \n\nMethod Description: {user_goal_desc}
    \n\n\n**Important Dependency Description and Constraint Descriptions**:
    \n{verb_constrs}
    \n\n\nInstructions:
    \n\n1. Analyze, carefully, each constraint to make the entire dependency and satisfy the listed set of single constraints.
    \n\n2. Consider each piece of information given such as the the initial database and dependency parameters to generate the user known parameters.
    When all three are combined, they will make the overall listed dependency and atisfy the listed set of single constraints.
    \n\n3. {database_prompt}
    \n\n4. {dep_params_prompt}
    \n\n5. {user_known_prompt}
    \n\n6. Additionally, please analyze the database and parameter state against the constraints in the "valid_user_known_existence_explanation_str" field.
    \n\ta. If a violation exists, explain in under 200 words:
    \n\t\ti. What is wrong (specific elements of the database or parameters that violate constraints).
    \n\t\tii. Why it violates the constraints.
    \n\t\tiii. What should be done to fix it (removal, addition, modification, etc).
    \n\tb. If no violations exist, explain in under 50 words that the database and parameters satisfy all constraints. Put each point made in bullet points.
    \n\n7. Please also provide a boolean decision of the aforementioned existance of the violation in the "valid_user_known_existence_decision_bool" field.
    \n\ta. If there exists a valid user known, please return "True" for this parameter.
    \n\tb. If there does not exist a valid user known, please return "False" for this parameter.
"""
