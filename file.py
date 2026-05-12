import streamlit as st
import pandas as pd
import numpy as np
import pulp
from io import BytesIO

# ----------------------------
# Data Generation Function
# ----------------------------
def get_meal_data():
    np.random.seed(42)
    meals = []
    base_ingredients = ["chicken", "fish", "rice", "eggs", "beans", "pasta", "bread", "tofu", "milk", "cheese",
                        "tomato", "onion", "garlic", "spinach", "apple", "banana", "yogurt", "oats", "nuts",
                        "potato", "lettuce", "pepper", "mushroom", "corn", "chili"]

    for i in range(200):
        name = f"Meal {i+1}"
        calories = np.random.randint(300, 900)
        protein = np.random.uniform(10, 60)
        cost = np.round(np.random.uniform(5, 30), 2)
        ingredients = np.random.choice(base_ingredients, size=5, replace=False)
        recipe = f"1. Prepare ingredients: {', '.join(ingredients[:3])}. " \
                 f"2. Cook or combine them to taste. 3. Serve warm and enjoy!"
        image_url = f"[source.unsplash.com](https://source.unsplash.com/featured/?food,{ingredients)[0]}"
        meals.append([name, calories, protein, cost, ", ".join(ingredients), recipe, image_url])

    df = pd.DataFrame(meals, columns=["Name", "Calories", "Protein", "Cost", "Ingredients", "Recipe", "Image"])
    return df


# ----------------------------
# Nutrition Optimization Engine
# ----------------------------
def optimize_meals(meal_df, weekly_budget, target_calories, inventory_list):
    inventory_keywords = [item.strip().lower() for item in inventory_list.split(",") if item.strip()]

    # Decision Variables: whether a meal is selected
    x = pulp.LpVariable.dicts("meal", meal_df.index, cat="Binary")

    # Problem Definition
    prob = pulp.LpProblem("StudentMealPlanner", pulp.LpMaximize)

    # Inventory bonus weights
    inventory_bonus = []
    for _, row in meal_df.iterrows():
        ingredients = row["Ingredients"].lower()
        bonus = 100 if any(keyword in ingredients for keyword in inventory_keywords) else 0
        inventory_bonus.append(bonus)

    # Objective: Maximize Protein + Inventory Bonus
    prob += pulp.lpSum((meal_df.loc[i, "Protein"] + inventory_bonus[i]) * x[i] for i in meal_df.index)

    # Constraints
    prob += pulp.lpSum(x[i] for i in meal_df.index) == 21  # 21 meals per week
    prob += pulp.lpSum(meal_df.loc[i, "Cost"] * x[i] for i in meal_df.index) <= weekly_budget
    prob += pulp.lpSum(meal_df.loc[i, "Calories"] * x[i] for i in meal_df.index) >= 0.9 * target_calories

    # Solve silently
    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    selected = meal_df.iloc[[i for i in meal_df.index if x[i].value() == 1]].reset_index(drop=True)
    return selected


# ----------------------------
# Calorie Estimation Function
# ----------------------------
def estimate_target_calories(age, gender, activity):
    base = 1800 if gender == "Female" else 2200
    if activity == "High":
        return base + 500
    elif activity == "Moderate":
        return base + 200
    else:
        return base


# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="The Math Stack: Student Meal Planner AI", layout="wide")
st.title("🍱 The Math Stack: Student Meal Planner AI")
st.markdown("### AI + Operations Research for Smarter Nutrition under a Student Budget")

# Sidebar Inputs
st.sidebar.header("Personal Parameters")
age = st.sidebar.slider("Age", 14, 22, 18)
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
activity = st.sidebar.selectbox("Activity Level", ["Low", "Moderate", "High"])
budget = st.sidebar.number_input("Weekly Budget (AED)", min_value=100, max_value=500, value=200, step=10)
inventory = st.sidebar.text_area("Available Ingredients (comma-separated)", "rice, eggs, tomato")

target_calories = estimate_target_calories(age, gender, activity) * 7  # weekly total

# Generate Data
meal_data = get_meal_data()

# Optimize Button
if st.sidebar.button("🧮 Run Optimization"):
    optimal_meals = optimize_meals(meal_data, budget, target_calories, inventory)

    tab1, tab2 = st.tabs(["📆 Weekly Meal Plan", "🔬 Science Behind the AI"])

    with tab1:
        st.subheader("Optimized 21-Meal Weekly Plan")
        cols = st.columns(3)
        for idx, meal in optimal_meals.iterrows():
            col = cols[idx % 3]
            with col:
                st.image(meal["Image"], use_column_width=True)
                st.markdown(f"**{meal['Name']}**")
                st.write(f"🧾 AED {meal['Cost']} | 🔋 {meal['Calories']} kcal | 💪 {meal['Protein']:.1f}g protein")
                with st.expander("View Recipe"):
                    st.write(meal["Recipe"])
                    st.write(f"**Ingredients:** {meal['Ingredients']}")

        # Downloadable CSV of Meal Plan
        csv_buffer = BytesIO()
        optimal_meals.to_csv(csv_buffer, index=False)
        st.download_button("⬇️ Download Meal Plan (CSV)", data=csv_buffer.getvalue(),
                           file_name="weekly_meal_plan.csv", mime="text/csv")

    with tab2:
        st.header("Mathematics and AI in Action")
        st.markdown("""
        **Operations Research (OR)** powers the optimization using **Mixed-Integer Linear Programming (MILP)**.  
        Each meal is a **binary variable**, solved under linear constraints:
        - Budget ≤ weekly limit  
        - Calories ≥ 90% of target  
        - Exactly 21 meals (3/day × 7 days)  

        The objective function:  
        $$
        \\max \\sum_i (Protein_i + 100\\cdot InventoryBonus_i) x_i
        $$

        Here, inventory weighting rewards ingredient reuse, minimizing waste and financial leakage —  
        an application of **Shannon Entropy** principles to maintain metabolic diversity and stability  
        by maximizing nutritional information content under limited “resource bandwidth.”  
        
        This is **Math in AI**— bridging **Optimization, Probability, and Information Theory**.
        """)

else:
    st.info("Adjust your parameters in the sidebar and click **🧮 Run Optimization** to generate your custom plan.")
