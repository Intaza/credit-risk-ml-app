import gradio as gr
from train_model import SyntheticDataModel

MODEL_PATH = "model/synthetic_credit_model.pkl"

model = SyntheticDataModel()
model.load(MODEL_PATH)

def predict_credit(gender, own_car, own_realty, children, income, income_type,
                   education, family_status, housing, age_years, emp_years,
                   work_phone, phone, email, occupation, fam_members):

    input_dict = {
        'CODE_GENDER': gender,
        'FLAG_OWN_CAR': own_car,
        'FLAG_OWN_REALTY': own_realty,
        'CNT_CHILDREN': int(children),
        'AMT_INCOME_TOTAL': float(income),
        'NAME_INCOME_TYPE': income_type,
        'NAME_EDUCATION_TYPE': education,
        'NAME_FAMILY_STATUS': family_status,
        'NAME_HOUSING_TYPE': housing,
        'DAYS_BIRTH': int(age_years) * 365,
        'DAYS_EMPLOYED': int(emp_years) * 365,
        'FLAG_WORK_PHONE': int(work_phone),
        'FLAG_PHONE': int(phone),
        'FLAG_EMAIL': int(email),
        'OCCUPATION_TYPE': occupation,
        'CNT_FAM_MEMBERS': int(fam_members)
    }

    pred, proba = model.predict_from_dict(input_dict)
    prob_approved = proba[1] if proba is not None else 0.5
    status = "✅ APPROVED" if pred == 1 else "❌ REJECTED"

    # Explanation logic
    if prob_approved > 0.8:
        explanation = "Strong applicant profile with high income and stable employment."
    elif prob_approved > 0.6:
        explanation = "Moderate approval likelihood with some minor risk factors."
    elif prob_approved > 0.4:
        explanation = "Borderline case with mixed financial indicators."
    else:
        explanation = "High risk profile due to financial instability indicators."

    return status, f"{prob_approved:.2%}", explanation


with gr.Blocks(theme=gr.themes.Base(primary_hue="slate", neutral_hue="gray"), title="Credit Approval Predictor") as demo:

    gr.Markdown(
        """
        # 🏦 Credit Card Approval Predictor  
        ### Model to predict credit card application approval. 
        Enter applicant details to estimate approval probability.
        """
    )

    with gr.Row():
        with gr.Column():
            gr.Markdown("### 👤 Personal Information")
            gender = gr.Dropdown(['M','F'], label="Gender", value='M')
            age = gr.Slider(18, 80, value=30, label="Age (years)")
            family_status = gr.Dropdown(
                ['Married','Single / not married','Civil marriage','Separated','Widow'],
                label="Family Status",
                value='Married'
            )
            children = gr.Slider(0, 8, step=1, value=0, label="Number of Children")
            fam_members = gr.Slider(1, 10, value=2, label="Total Family Members")

        with gr.Column():
            gr.Markdown("### 💼 Employment & Income")
            income = gr.Number(label="Annual Income ($)", value=60000)
            income_type = gr.Dropdown(
                ['Working','Commercial associate','State servant','Pensioner','Student'],
                label="Income Type",
                value='Working'
            )
            emp_years = gr.Slider(0, 40, value=5, label="Years Employed")
            occupation = gr.Dropdown(
                ['Managers','Core staff','Sales staff','Accountants','IT staff','Medicine staff',
                 'Laborers','Drivers','Cleaning staff','Security staff','Unknown'],
                label="Occupation",
                value='Managers'
            )
            education = gr.Dropdown(
                ['Higher education','Secondary / secondary special','Incomplete higher',
                 'Lower secondary','Academic degree'],
                label="Education Level",
                value='Higher education'
            )

    gr.Markdown("### 🏠 Assets & Contact Details")

    with gr.Row():
        own_car = gr.Radio(['Y','N'], label="Owns a Car?", value='Y')
        own_realty = gr.Radio(['Y','N'], label="Owns Property?", value='Y')
        housing = gr.Dropdown(
            ['House / apartment','Rented apartment','With parents','Municipal apartment','Office apartment'],
            label="Housing Type",
            value='House / apartment'
        )

    with gr.Row():
        work_phone = gr.Radio([1, 0], label="Has Work Phone?", value=1)
        phone = gr.Radio([1, 0], label="Has Personal Phone?", value=1)
        email = gr.Radio([1, 0], label="Has Email?", value=1)

    predict_btn = gr.Button("Predict Credit Approval")

    gr.Markdown("## 📊 Prediction Result")
    status_out = gr.Textbox(label="Decision")
    prob_out = gr.Textbox(label="Approval Probability")
    explanation_out = gr.Textbox(label="Model Explanation")

    predict_btn.click(
        fn=predict_credit,
        inputs=[gender, own_car, own_realty, children, income, income_type,
                education, family_status, housing, age, emp_years,
                work_phone, phone, email, occupation, fam_members],
        outputs=[status_out, prob_out, explanation_out]
    )

    gr.Examples(
        examples=[
            ['M','Y','Y',0,150000,'Working','Higher education','Married','House / apartment',35,10,1,1,1,'Managers',2],
            ['F','N','Y',1,55000,'Working','Secondary / secondary special','Married','House / apartment',32,6,1,1,1,'Accountants',3],
            ['M','N','N',3,18000,'Working','Lower secondary','Separated','Municipal apartment',45,1,0,0,0,'Laborers',5]
        ],
        inputs=[gender, own_car, own_realty, children, income, income_type,
                education, family_status, housing, age, emp_years,
                work_phone, phone, email, occupation, fam_members]
    )

if __name__ == "__main__":
    demo.launch()
