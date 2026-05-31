import os
from flask import Flask, render_template, request, send_file
import pandas as pd
import random
import joblib
import pdfkit
import io

app = Flask(__name__)
base_dir = os.path.dirname(os.path.abspath(__file__))

# Load model and skills dataset from the current project directory
skills_df = pd.read_csv(os.path.join(base_dir, 'skills_datset.csv'))
model = joblib.load(os.path.join(base_dir, 'resume_model.pkl'))
vectorizer = joblib.load(os.path.join(base_dir, 'tfidf_vectorizer.pkl'))

wkhtml_path = r'C:\Program Files\wkhtmltopdf\bin\wkhtmltopdf.exe'
config = pdfkit.configuration(wkhtmltopdf=wkhtml_path) if os.path.exists(wkhtml_path) else None

@app.route('/')
def index():
    fields = skills_df['Field'].dropna().unique().tolist()
    return render_template('index.html', fields=fields)

@app.route('/generate', methods=['POST'])
def generate_resume():
    name = request.form['name']
    email = request.form['email']
    education = request.form['education']
    selected_field = request.form['field']
    resume_text = request.form['resume']
    summary = request.form.get('summary')

    # ✅ Cleanly split and remove empty/space-only lines
    projects = [p.strip() for p in request.form.get('projects', '').split('\n') if p.strip()]
    certifications = [c.strip() for c in request.form.get('certifications', '').split('\n') if c.strip()]

    action = request.form.get('action')  # either 'preview' or 'download'

    # Predict resume category
    resume_vector = vectorizer.transform([resume_text])
    predicted_category = model.predict(resume_vector)[0]

    # Recommend skills
    skills_row = skills_df[skills_df['Field'] == selected_field]
    if not skills_row.empty:
        skills_list = skills_row['Skills'].values[0].split(';')
        recommended_skills = random.sample(skills_list, min(4, len(skills_list)))
    else:
        recommended_skills = []

    # Render resume
    rendered_html = render_template(
        'resume_template.html',
        name=name,
        email=email,
        education=education,
        field=selected_field,
        predicted=predicted_category,
        skills=recommended_skills,
        summary=summary,
        projects=projects,
        certifications=certifications,
        resume=resume_text,
        preview=(action != 'download')
    )

    if action == 'download':
        if config is not None:
            pdf_bytes = pdfkit.from_string(rendered_html, False, configuration=config)
        else:
            pdf_bytes = pdfkit.from_string(rendered_html, False)
        return send_file(
            io.BytesIO(pdf_bytes),
            download_name='resume.pdf',
            as_attachment=True,
            mimetype='application/pdf'
        )
    else:
        return rendered_html

if __name__ == '__main__':
    app.run(debug=True)
