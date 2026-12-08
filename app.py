from flask import (
    Flask, render_template, request, jsonify, session,
    redirect, url_for, flash, Response, stream_with_context
)
from sentence_transformers import SentenceTransformer, util
import pandas as pd
from ollama import Client
import json
import numpy as np
import random
import os
import re
from functools import wraps
from dotenv import load_dotenv
from database import (
    init_db, save_user, verify_user, get_user_details,
    save_quiz_results, load_quiz_results, check_quiz_results,
    save_learning_path, load_learning_path,
    get_career_brief, save_career_brief
)

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv('SECRET_KEY', 'your-secret-key-here')

OLLAMA_MODEL = os.getenv('OLLAMA_MODEL', 'gpt-oss:120b-cloud')
OLLAMA_API_KEY = os.getenv('OLLAMA_API_KEY', '').strip()
# Cloud API when a key is present; otherwise local Ollama.
OLLAMA_HOST = os.getenv(
    'OLLAMA_HOST',
    'https://ollama.com' if OLLAMA_API_KEY else 'http://127.0.0.1:11434'
).rstrip('/')
SIMILARITY_THRESHOLD = float(os.getenv('SIMILARITY_THRESHOLD', '0.45'))


def _build_ollama_client():
    headers = {}
    if OLLAMA_API_KEY:
        headers['Authorization'] = f'Bearer {OLLAMA_API_KEY}'
    return Client(host=OLLAMA_HOST, headers=headers or None)


ollama_client = _build_ollama_client()
if OLLAMA_API_KEY:
    print(f"Ollama cloud client ready → {OLLAMA_HOST} (model={OLLAMA_MODEL})")
else:
    print(
        f"Ollama local client → {OLLAMA_HOST} (model={OLLAMA_MODEL}). "
        "Set OLLAMA_API_KEY in .env to use ollama.com cloud."
    )

init_db()

model = SentenceTransformer('paraphrase-MiniLM-L6-v2')

df = pd.read_excel('career_guidance_qna.xlsx')
df['question_embedding'] = df['Question'].apply(
    lambda x: model.encode(x, convert_to_tensor=True)
)

# ---------------------------------------------------------------------------
# Career catalog for semantic explore
# ---------------------------------------------------------------------------
CAREERS = [
    {
        'title': 'Software Development',
        'slug': 'software-development',
        'category': 'Technology',
        'description': 'Build applications, systems, and tools using programming languages. Work with teams to design, code, test, and ship software products.',
        'salary_range': '$85,000 - $150,000',
        'skills': ['Programming', 'Problem Solving', 'Git', 'Data Structures'],
    },
    {
        'title': 'Data Science',
        'slug': 'data-science',
        'category': 'Technology',
        'description': 'Analyze data to find insights, build predictive models, and help organizations make evidence-based decisions using statistics and machine learning.',
        'salary_range': '$90,000 - $160,000',
        'skills': ['Statistics', 'Python', 'Machine Learning', 'Data Visualization'],
    },
    {
        'title': 'Cybersecurity',
        'slug': 'cybersecurity',
        'category': 'Technology',
        'description': 'Protect systems and data from threats. Assess risks, monitor networks, respond to incidents, and design secure architectures.',
        'salary_range': '$80,000 - $140,000',
        'skills': ['Network Security', 'Risk Analysis', 'Incident Response', 'Compliance'],
    },
    {
        'title': 'UX/UI Design',
        'slug': 'ux-ui-design',
        'category': 'Creative',
        'description': 'Design digital product experiences that are useful and delightful. Research users, create wireframes, and craft visual interfaces.',
        'salary_range': '$70,000 - $120,000',
        'skills': ['User Research', 'Figma', 'Visual Design', 'Prototyping'],
    },
    {
        'title': 'Project Management',
        'slug': 'project-management',
        'category': 'Business',
        'description': 'Plan, coordinate, and deliver projects on time and on budget. Align stakeholders, manage risks, and keep teams productive.',
        'salary_range': '$75,000 - $130,000',
        'skills': ['Leadership', 'Planning', 'Communication', 'Risk Management'],
    },
    {
        'title': 'Digital Marketing',
        'slug': 'digital-marketing',
        'category': 'Business',
        'description': 'Grow audiences and revenue through content, SEO, paid media, email, and analytics. Blend creativity with performance data.',
        'salary_range': '$65,000 - $110,000',
        'skills': ['Content Strategy', 'SEO', 'Analytics', 'Campaign Management'],
    },
    {
        'title': 'Business Analysis',
        'slug': 'business-analysis',
        'category': 'Business',
        'description': 'Bridge business needs and technical solutions. Gather requirements, map processes, and help teams ship the right product.',
        'salary_range': '$70,000 - $120,000',
        'skills': ['Requirements Gathering', 'Process Mapping', 'Stakeholder Management'],
    },
    {
        'title': 'Content Creation',
        'slug': 'content-creation',
        'category': 'Creative',
        'description': 'Create written, video, or audio content that informs and engages audiences across platforms and brands.',
        'salary_range': '$55,000 - $95,000',
        'skills': ['Writing', 'Storytelling', 'Video Editing', 'Audience Growth'],
    },
    {
        'title': 'Research Science',
        'slug': 'research-science',
        'category': 'Science',
        'description': 'Design experiments, analyze results, and publish findings that advance knowledge in a scientific field.',
        'salary_range': '$75,000 - $140,000',
        'skills': ['Research Methods', 'Data Analysis', 'Scientific Writing', 'Critical Thinking'],
    },
    {
        'title': 'Biomedical Engineering',
        'slug': 'biomedical-engineering',
        'category': 'Science',
        'description': 'Apply engineering principles to healthcare—devices, diagnostics, imaging, and regenerative technologies.',
        'salary_range': '$80,000 - $130,000',
        'skills': ['Biology', 'Engineering Design', 'Medical Devices', 'Regulatory Awareness'],
    },
    {
        'title': 'Environmental Science',
        'slug': 'environmental-science',
        'category': 'Science',
        'description': 'Study ecosystems and human impact. Support conservation, sustainability policy, and environmental assessment work.',
        'salary_range': '$65,000 - $100,000',
        'skills': ['Field Research', 'GIS', 'Environmental Policy', 'Data Collection'],
    },
    {
        'title': 'Art Direction',
        'slug': 'art-direction',
        'category': 'Creative',
        'description': 'Lead visual creative direction for campaigns, brands, or productions. Guide teams of designers and creatives.',
        'salary_range': '$75,000 - $130,000',
        'skills': ['Creative Leadership', 'Brand Strategy', 'Visual Systems', 'Collaboration'],
    },
]

CAREER_BY_SLUG = {c['slug']: c for c in CAREERS}
CAREER_EMBED_TEXTS = [
    f"{c['title']}. {c['category']}. {c['description']} Skills: {', '.join(c['skills'])}"
    for c in CAREERS
]
CAREER_EMBEDDINGS = model.encode(CAREER_EMBED_TEXTS, convert_to_tensor=True)


def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'username' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function


def slugify(title):
    return re.sub(r'[^a-z0-9]+', '-', title.lower()).strip('-')


def _message_content(response):
    """Normalize ollama SDK dict / object chat chunks to plain text."""
    if response is None:
        return ''
    if isinstance(response, dict):
        message = response.get('message') or {}
        if isinstance(message, dict):
            return message.get('content') or ''
        return getattr(message, 'content', '') or ''
    message = getattr(response, 'message', None)
    if message is None:
        return ''
    if isinstance(message, dict):
        return message.get('content') or ''
    return getattr(message, 'content', '') or ''


def call_ollama(prompt, system=None):
    """Non-streaming Ollama chat helper (cloud API key or local host)."""
    if 'ollama.com' in OLLAMA_HOST and not OLLAMA_API_KEY:
        raise RuntimeError(
            'OLLAMA_API_KEY is required for https://ollama.com. '
            'Add it to your .env file.'
        )
    messages = []
    if system:
        messages.append({'role': 'system', 'content': system})
    messages.append({'role': 'user', 'content': prompt})
    response = ollama_client.chat(model=OLLAMA_MODEL, messages=messages)
    return _message_content(response)


def stream_ollama(prompt, system=None):
    """Yield token chunks from Ollama (cloud API key or local host)."""
    if 'ollama.com' in OLLAMA_HOST and not OLLAMA_API_KEY:
        raise RuntimeError(
            'OLLAMA_API_KEY is required for https://ollama.com. '
            'Add it to your .env file.'
        )
    messages = []
    if system:
        messages.append({'role': 'system', 'content': system})
    messages.append({'role': 'user', 'content': prompt})
    stream = ollama_client.chat(model=OLLAMA_MODEL, messages=messages, stream=True)
    for chunk in stream:
        content = _message_content(chunk)
        if content:
            yield content


def parse_json_from_llm(text, fallback=None):
    """Extract JSON object/array from an LLM reply."""
    if fallback is None:
        fallback = {}
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r'```(?:json)?\s*([\s\S]*?)```', text)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass
    match = re.search(r'(\{[\s\S]*\}|\[[\s\S]*\])', text)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    return fallback


def get_user_quiz_context(username=None):
    """Return quiz context from session or DB."""
    username = username or session.get('username')
    quiz_results = session.get('quiz_results')
    if quiz_results and quiz_results.get('category_scores'):
        return quiz_results

    if username:
        scores, matches, summary, ai_summary = load_quiz_results(username)
        if scores:
            quiz_results = {
                'category_scores': scores,
                'career_matches': matches or [],
                'profile_summary': summary or {},
                'ai_summary': ai_summary
            }
            session['quiz_results'] = quiz_results
            return quiz_results
    return None


def format_profile_context(quiz_results):
    if not quiz_results:
        return "The user has not completed the career quiz yet."

    scores = quiz_results.get('category_scores') or {}
    matches = quiz_results.get('career_matches') or []
    summary = quiz_results.get('profile_summary') or {}

    score_line = ', '.join(f"{k}: {round(v, 1)}%" for k, v in scores.items())
    top_careers = ', '.join(
        f"{c.get('title', c)} ({c.get('match_score', '?')}%)"
        if isinstance(c, dict) else str(c)
        for c in matches[:3]
    )
    strengths = ', '.join(summary.get('strengths', []) or ['n/a'])
    growth = ', '.join(summary.get('areas_for_growth', []) or ['n/a'])

    return (
        f"Category scores: {score_line or 'n/a'}. "
        f"Top career matches: {top_careers or 'n/a'}. "
        f"Strengths: {strengths}. Areas for growth: {growth}."
    )


def find_most_similar_answer(user_question):
    user_question_embedding = model.encode(user_question, convert_to_tensor=True)
    similarities = [
        util.pytorch_cos_sim(user_question_embedding, emb).item()
        for emb in df['question_embedding']
    ]
    best_idx = int(np.argmax(similarities))
    best_score = similarities[best_idx]
    row = df.iloc[best_idx]
    return row['Question'], row['Answer'], best_score


def build_chat_prompt(chat_history, relevant_question, relevant_answer, similarity, profile_context):
    history_text = ""
    for entry in chat_history[:-1]:
        history_text += f"User: {entry['user']}\nBot: {entry.get('bot') or ''}\n"

    grounded = similarity >= SIMILARITY_THRESHOLD
    if grounded:
        grounding = (
            f"Use this FAQ grounding (similarity {similarity:.2f}):\n"
            f"Related question: {relevant_question}\n"
            f"Related answer: {relevant_answer}\n"
            "Answer the user's question using this grounding when relevant, "
            "and personalize with their quiz profile."
        )
    else:
        grounding = (
            f"No strong FAQ match was found (best similarity {similarity:.2f}). "
            "Say clearly that you are giving general career guidance (not from a "
            "specific FAQ match), then answer helpfully using the user's quiz profile "
            "and career best practices."
        )

    prompt = (
        "You are Career Compass, a professional career guidance chatbot.\n"
        f"User profile context: {profile_context}\n\n"
        f"{grounding}\n\n"
        f"Conversation so far:\n{history_text}"
        f"User: {chat_history[-1]['user']}\n"
        "Respond directly, clearly, and concisely. Avoid inventing credentials or employers."
    )
    return prompt


def generate_ai_quiz_insights(category_scores, career_matches, profile_summary):
    prompt = (
        "You are a career coach. Based on this quiz result, write personalized insights.\n"
        f"Scores: {json.dumps(category_scores)}\n"
        f"Matches: {json.dumps(career_matches)}\n"
        f"Profile: {json.dumps(profile_summary)}\n\n"
        "Return ONLY valid JSON with this shape:\n"
        "{\n"
        '  "narrative": "2-4 sentence paragraph explaining the overall profile",\n'
        '  "strengths": ["strength1", "strength2", "strength3"],\n'
        '  "fit_reasons": ["why top careers fit", "..."],\n'
        '  "next_steps": ["actionable step 1", "step 2", "step 3"]\n'
        "}"
    )
    try:
        raw = call_ollama(prompt, system="Return only JSON. No markdown.")
        parsed = parse_json_from_llm(raw, fallback={})
        if parsed.get('narrative') and parsed.get('next_steps'):
            return parsed
    except Exception as e:
        print(f"AI quiz insights failed: {e}")

    top = career_matches[0]['title'] if career_matches else 'your top matches'
    return {
        'narrative': (
            f"Your profile shows a balanced mix of strengths with a leaning toward roles like {top}. "
            "Use the recommended careers as a starting point and deepen the skills that appear most often."
        ),
        'strengths': profile_summary.get('strengths', [])[:3],
        'fit_reasons': [
            reason
            for career in career_matches[:2]
            for reason in career.get('match_reasons', [])
        ][:3] or ['Your quiz responses align with the skills these roles reward.'],
        'next_steps': [
            f"Explore what a week looks like in {top}",
            'Build a short learning plan for the top 2 missing skills',
            'Practice explaining your career interests in a short pitch'
        ]
    }


def get_random_quote():
    with open('motivational_quotes_500.txt', 'r', encoding='utf-8') as file:
        quotes = file.readlines()
        return random.choice(quotes).strip()


# Career quiz questions
career_quiz = [
    {
        "category": "Personality & Work Style",
        "questions": [
            {
                "question": "How do you prefer working?",
                "options": ["In a team", "Alone", "A mix of both", "Leading and managing a team"]
            },
            {
                "question": "What type of environment do you enjoy?",
                "options": ["Fast-paced and dynamic", "Stable and predictable", "Creative and flexible", "Structured and disciplined"]
            },
            {
                "question": "How do you approach problem-solving?",
                "options": ["Logically and analytically", "Creatively and intuitively", "Practically and hands-on", "Strategically and systematically"]
            }
        ]
    },
    {
        "category": "Skills & Strengths",
        "questions": [
            {
                "question": "Which task sounds the most enjoyable?",
                "options": ["Writing a story, designing something, or making music",
                            "Solving a complex math problem or coding a program",
                            "Fixing, building, or crafting something with your hands",
                            "Leading a project, making decisions, or managing people"]
            },
            {
                "question": "What do people often praise you for?",
                "options": ["Your creativity and imagination",
                            "Your problem-solving and analytical thinking",
                            "Your ability to work hard and get things done",
                            "Your leadership and communication skills"]
            }
        ]
    },
    {
        "category": "Interests & Passion",
        "questions": [
            {
                "question": "Which subject do you enjoy the most?",
                "options": ["Arts, Literature, or Music",
                            "Science, Technology, or Math",
                            "Business, Finance, or Marketing",
                            "Psychology, Education, or Social Sciences"]
            },
            {
                "question": "If money weren't a concern, what would you love to do every day?",
                "options": ["Create art, music, films, or stories",
                            "Build software, gadgets, or research new ideas",
                            "Manage a business, invest, or plan financial strategies",
                            "Help people improve their lives or teach others"]
            }
        ]
    },
    {
        "category": "Values & Motivation",
        "questions": [
            {
                "question": "What is most important to you in a career?",
                "options": ["Creativity and freedom to express yourself",
                            "Intellectual challenge and innovation",
                            "Financial security and high income",
                            "Making a meaningful impact on others"]
            },
            {
                "question": "How do you define success?",
                "options": ["Creating something that inspires people",
                            "Solving problems and making discoveries",
                            "Building wealth and achieving financial freedom",
                            "Positively influencing and helping others"]
            }
        ]
    },
    {
        "category": "Work-Life Preferences",
        "questions": [
            {
                "question": "Would you prefer a job that requires travel?",
                "options": ["Yes, I love exploring new places and cultures",
                            "Sometimes, but I prefer a stable base",
                            "No, I prefer working in one location",
                            "Only if it helps me grow professionally"]
            }
        ]
    },
    {
        "category": "Ikigai-Based Questions",
        "questions": [
            {
                "question": "What do you truly love doing, even if you're not paid for it?",
                "options": ["Creating art, writing, or performing",
                            "Solving puzzles, coding, or analyzing data",
                            "Talking to people, networking, or selling ideas",
                            "Helping others grow and achieve their goals"]
            },
            {
                "question": "What are you naturally good at or find easy to learn?",
                "options": ["Communicating and storytelling",
                            "Logical thinking and technical problem-solving",
                            "Negotiation, leadership, and decision-making",
                            "Empathy, listening, and motivating others"]
            },
            {
                "question": "What does the world need that you feel passionate about?",
                "options": ["More creativity and artistic expression",
                            "Better technology, science, and efficiency",
                            "Stronger businesses, economies, and leadership",
                            "More education, support, and emotional well-being"]
            },
            {
                "question": "What skills or work can you be paid for?",
                "options": ["Content creation, graphic design, or entertainment",
                            "Engineering, software development, or research",
                            "Business management, finance, or marketing",
                            "Teaching, counseling, or healthcare"]
            },
            {
                "question": "What activity makes you lose track of time?",
                "options": ["Creating something new (writing, designing, building)",
                            "Solving puzzles, researching, or experimenting with ideas",
                            "Planning strategies, making deals, or organizing events",
                            "Talking to people, mentoring, or guiding others"]
            },
            {
                "question": "If you could help others in one way, what would it be?",
                "options": ["Inspiring them through creativity",
                            "Providing technical solutions to their problems",
                            "Teaching them how to grow wealth and businesses",
                            "Supporting their personal growth and mental well-being"]
            },
            {
                "question": "What do you want to be remembered for?",
                "options": ["My creative contributions to the world",
                            "My innovations and problem-solving skills",
                            "My ability to lead, build, and inspire businesses",
                            "My kindness and impact on people's lives"]
            },
            {
                "question": "What career would make you feel excited to wake up every day?",
                "options": ["A career where I create and express myself",
                            "A career where I solve meaningful problems",
                            "A career where I lead, build, and make decisions",
                            "A career where I help, heal, or guide others"]
            }
        ]
    }
]


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        if verify_user(username, password):
            session['username'] = username
            return redirect(url_for('app_home'))
        flash('Invalid username or password', 'error')
    return render_template('login.html')


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        email = request.form.get('email')
        if save_user(username, password, email):
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        flash('Username already exists!', 'error')
    return render_template('signup.html')


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))


# ---------------------------------------------------------------------------
# Core pages
# ---------------------------------------------------------------------------
@app.route('/')
def landing():
    logged_in = 'username' in session
    if logged_in:
        tool_links = {
            'chat': url_for('chat'),
            'quiz': url_for('quiz'),
            'learning': url_for('learning'),
            'resume': url_for('resume'),
            'interview': url_for('interview'),
            'explore': url_for('explore'),
        }
    else:
        signup = url_for('signup')
        tool_links = {
            'chat': signup,
            'quiz': signup,
            'learning': signup,
            'resume': signup,
            'interview': signup,
            'explore': signup,
        }
    return render_template('landing.html', logged_in=logged_in, tool_links=tool_links)


@app.route('/app')
@login_required
def app_home():
    quote = get_random_quote()
    return render_template('index.html', quote=quote)


@app.route('/home')
@login_required
def index():
    """Back-compat alias for the authenticated home."""
    return redirect(url_for('app_home'))


@app.route('/quiz')
@login_required
def quiz():
    return render_template('quiz.html', questions=career_quiz)


@app.route('/chat')
@login_required
def chat():
    if 'chat_history' not in session:
        session['chat_history'] = []
    quiz_results = get_user_quiz_context()
    return render_template(
        'chat.html',
        chat_history=session['chat_history'],
        has_profile=bool(quiz_results)
    )


@app.route('/insights')
@login_required
def insights():
    quiz_results = get_user_quiz_context()
    if not quiz_results:
        flash('Take the career quiz first to see insights.', 'error')
        return redirect(url_for('quiz'))
    return render_template(
        'insights.html',
        career_matches=quiz_results.get('career_matches', []),
        profile_summary=quiz_results.get('profile_summary', {}),
        category_scores=quiz_results.get('category_scores', {}),
        ai_summary=quiz_results.get('ai_summary')
    )


@app.route('/explore')
@login_required
def explore():
    return render_template('explore.html', careers=CAREERS)


@app.route('/explore/<slug>')
@login_required
def explore_detail(slug):
    career = CAREER_BY_SLUG.get(slug)
    if not career:
        # Try matching quiz career titles that may use slightly different slugs
        for c in CAREERS:
            if c['slug'] == slug or slugify(c['title']) == slug:
                career = c
                break
    if not career:
        # Accept free-form titles from insights links
        title = slug.replace('-', ' ').title()
        career = {
            'title': title,
            'slug': slug,
            'category': 'General',
            'description': f'An overview of a career in {title}.',
            'salary_range': 'Varies by region and experience',
            'skills': []
        }

    cached = get_career_brief(slug)
    brief = cached['brief'] if cached else None
    return render_template('explore_detail.html', career=career, brief=brief)


@app.route('/api/career_brief/<slug>', methods=['POST'])
@login_required
def api_career_brief(slug):
    career = CAREER_BY_SLUG.get(slug)
    title = career['title'] if career else slug.replace('-', ' ').title()
    description = career['description'] if career else ''

    cached = get_career_brief(slug)
    if cached:
        return jsonify({'success': True, 'brief': cached['brief'], 'cached': True})

    prompt = (
        f"Create a concise career brief for: {title}.\n"
        f"Background: {description}\n\n"
        "Return ONLY JSON:\n"
        "{\n"
        '  "outlook": "1-2 sentence job outlook",\n'
        '  "skills": ["skill1", "skill2", "skill3", "skill4"],\n'
        '  "day_in_life": "short paragraph of a typical day",\n'
        '  "starter_path": ["step1", "step2", "step3", "step4"]\n'
        "}"
    )
    try:
        raw = call_ollama(prompt, system="Return only JSON.")
        brief = parse_json_from_llm(raw, fallback={
            'outlook': f'{title} remains a solid career path with growing demand in many regions.',
            'skills': career['skills'] if career else ['Communication', 'Problem solving'],
            'day_in_life': f'Professionals in {title} balance focused work, collaboration, and continuous learning.',
            'starter_path': [
                f'Learn core foundations of {title}',
                'Build 1-2 portfolio projects',
                'Network with people already in the field',
                'Apply to entry or internship roles'
            ]
        })
        save_career_brief(slug, title, brief)
        return jsonify({'success': True, 'brief': brief, 'cached': False})
    except Exception as e:
        print(f"Career brief error: {e}")
        return jsonify({'error': 'Failed to generate career brief'}), 500


@app.route('/api/explore_search')
@login_required
def explore_search():
    query = request.args.get('q', '').strip()
    if not query:
        results = [
            {**c, 'score': 1.0}
            for c in CAREERS
        ]
        return jsonify({'results': results})

    query_emb = model.encode(query, convert_to_tensor=True)
    scores = util.pytorch_cos_sim(query_emb, CAREER_EMBEDDINGS)[0].tolist()
    ranked = sorted(
        [
            {**career, 'score': round(float(score), 3)}
            for career, score in zip(CAREERS, scores)
        ],
        key=lambda x: x['score'],
        reverse=True
    )
    return jsonify({'results': ranked[:8]})


@app.route('/submit_quiz', methods=['POST'])
@login_required
def submit_quiz():
    try:
        answers = request.json
        username = session.get('username')
        if not username:
            return jsonify({'error': 'User not logged in'}), 401

        category_scores = {
            'Creative': 0,
            'Analytical': 0,
            'Social': 0,
            'Entrepreneurial': 0
        }

        total_questions = max(len(answers), 1)
        for _, answer in answers.items():
            lower = answer.lower()
            if any(k in lower for k in ['art', 'create', 'design', 'music', 'write']):
                category_scores['Creative'] += 1
            if any(k in lower for k in ['solve', 'analyze', 'technical', 'research']):
                category_scores['Analytical'] += 1
            if any(k in lower for k in ['help', 'teach', 'guide', 'communicate']):
                category_scores['Social'] += 1
            if any(k in lower for k in ['lead', 'manage', 'business', 'decision']):
                category_scores['Entrepreneurial'] += 1

        for category in category_scores:
            category_scores[category] = (category_scores[category] / total_questions) * 100

        career_matches = [
            {
                'title': 'Software Development',
                'slug': 'software-development',
                'match_score': round(category_scores['Analytical'] * 0.7 + category_scores['Creative'] * 0.3),
                'required_skills': ['Programming', 'Problem Solving', 'Logical Thinking'],
                'match_reasons': ['Strong analytical skills', 'Interest in technical problem-solving']
            },
            {
                'title': 'UX/UI Design',
                'slug': 'ux-ui-design',
                'match_score': round(category_scores['Creative'] * 0.6 + category_scores['Social'] * 0.4),
                'required_skills': ['Design Principles', 'User Research', 'Visual Communication'],
                'match_reasons': ['Creative mindset', 'Understanding user needs']
            },
            {
                'title': 'Project Management',
                'slug': 'project-management',
                'match_score': round(
                    category_scores['Entrepreneurial'] * 0.5
                    + category_scores['Social'] * 0.3
                    + category_scores['Analytical'] * 0.2
                ),
                'required_skills': ['Leadership', 'Organization', 'Communication'],
                'match_reasons': ['Strong leadership qualities', 'Good communication skills']
            },
            {
                'title': 'Data Science',
                'slug': 'data-science',
                'match_score': round(category_scores['Analytical'] * 0.8 + category_scores['Creative'] * 0.2),
                'required_skills': ['Statistics', 'Machine Learning', 'Data Analysis'],
                'match_reasons': ['Strong analytical abilities', 'Interest in problem-solving']
            },
            {
                'title': 'Digital Marketing',
                'slug': 'digital-marketing',
                'match_score': round(
                    category_scores['Creative'] * 0.4
                    + category_scores['Social'] * 0.3
                    + category_scores['Entrepreneurial'] * 0.3
                ),
                'required_skills': ['Marketing Strategy', 'Content Creation', 'Analytics'],
                'match_reasons': ['Creative thinking', 'Understanding audience needs']
            }
        ]
        career_matches.sort(key=lambda x: x['match_score'], reverse=True)

        profile_summary = {
            'strengths': [
                'Creative problem-solving' if category_scores['Creative'] > 60 else 'Analytical thinking',
                'Technical expertise' if category_scores['Analytical'] > 60 else 'People skills',
                'Leadership abilities' if category_scores['Entrepreneurial'] > 60 else 'Team collaboration'
            ],
            'areas_for_growth': [
                'Technical skills' if category_scores['Analytical'] < 40 else 'Creative expression',
                'Communication skills' if category_scores['Social'] < 40 else 'Business acumen'
            ]
        }

        ai_summary = generate_ai_quiz_insights(category_scores, career_matches, profile_summary)

        session['quiz_results'] = {
            'category_scores': category_scores,
            'career_matches': career_matches,
            'profile_summary': profile_summary,
            'ai_summary': ai_summary
        }

        if save_quiz_results(username, category_scores, career_matches, profile_summary, ai_summary):
            check_quiz_results(username)
            return jsonify({
                'success': True,
                'career_matches': career_matches,
                'profile_summary': profile_summary,
                'ai_summary': ai_summary
            })
        return jsonify({'error': 'Failed to save quiz results'}), 500

    except Exception as e:
        print(f"Error in submit_quiz: {e}")
        return jsonify({'error': 'An error occurred while processing your quiz'}), 500


@app.route('/send_message', methods=['POST'])
@login_required
def send_message():
    data = request.json or {}
    user_message = (data.get('message') or '').strip()
    if not user_message:
        return jsonify({'error': 'Message is required'}), 400

    stream = bool(data.get('stream'))

    if 'chat_history' not in session:
        session['chat_history'] = []

    relevant_question, relevant_answer, similarity = find_most_similar_answer(user_message)
    quiz_results = get_user_quiz_context()
    profile_context = format_profile_context(quiz_results)

    session['chat_history'].append({"user": user_message, "bot": None})
    prompt = build_chat_prompt(
        session['chat_history'],
        relevant_question,
        relevant_answer,
        similarity,
        profile_context
    )
    system = "You are Career Compass, a helpful career guidance assistant."

    if stream:
        # Persist the pending user turn before headers are sent; bot text is
        # finalized via /api/finalize_chat after the stream completes.
        session.modified = True

        def generate():
            try:
                for token in stream_ollama(prompt, system=system):
                    yield token
            except Exception as e:
                yield f"\n\nSorry, I could not reach the AI model ({e})."

        return Response(
            stream_with_context(generate()),
            mimetype='text/plain; charset=utf-8',
            headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'}
        )

    try:
        enhanced_answer = call_ollama(prompt, system=system)
    except Exception as e:
        print(f"Chat Ollama error: {e}")
        enhanced_answer = (
            "I had trouble reaching the AI model just now. "
            "Please confirm Ollama is running and try again."
        )

    session['chat_history'][-1]['bot'] = enhanced_answer
    session.modified = True

    return jsonify({
        "answer": enhanced_answer,
        "similarity": round(similarity, 3),
        "grounded": similarity >= SIMILARITY_THRESHOLD,
        "chat_history": session['chat_history']
    })


@app.route('/api/finalize_chat', methods=['POST'])
@login_required
def finalize_chat():
    """Persist the bot reply after a streamed chat response finishes."""
    data = request.json or {}
    answer = (data.get('answer') or '').strip()
    if not answer:
        return jsonify({'error': 'answer is required'}), 400
    history = session.get('chat_history') or []
    if history and history[-1].get('bot') is None:
        history[-1]['bot'] = answer
        session['chat_history'] = history
        session.modified = True
    return jsonify({'success': True})


# ---------------------------------------------------------------------------
# Learning path
# ---------------------------------------------------------------------------
@app.route('/learning')
@login_required
def learning():
    quiz_results = get_user_quiz_context()
    matches = (quiz_results or {}).get('career_matches') or []
    saved = load_learning_path(session['username'])
    career_options = []
    for m in matches:
        if isinstance(m, dict):
            career_options.append(m.get('title'))
        else:
            career_options.append(str(m))
    for c in CAREERS:
        if c['title'] not in career_options:
            career_options.append(c['title'])
    return render_template(
        'learning.html',
        career_options=career_options,
        saved_path=saved,
        top_match=career_options[0] if career_options else None
    )


@app.route('/api/learning_path', methods=['POST'])
@login_required
def api_learning_path():
    data = request.json or {}
    career_title = (data.get('career_title') or '').strip()
    if not career_title:
        return jsonify({'error': 'career_title is required'}), 400

    quiz_results = get_user_quiz_context()
    profile_context = format_profile_context(quiz_results)

    prompt = (
        f"Create a practical 4-6 week learning roadmap for becoming job-ready in: {career_title}.\n"
        f"Personalize using this learner profile: {profile_context}\n\n"
        "Return ONLY JSON:\n"
        "{\n"
        '  "overview": "short paragraph",\n'
        '  "weeks": [\n'
        '    {"week": "Week 1-2", "focus": "...", "skills": ["..."], '
        '"resources": [{"name":"...","type":"free course/article/project","note":"..."}], '
        '"milestone": "..."}\n'
        "  ],\n"
        '  "milestones": ["overall milestone 1", "overall milestone 2"]\n'
        "}"
    )
    try:
        raw = call_ollama(prompt, system="Return only JSON with a realistic free-resource roadmap.")
        path = parse_json_from_llm(raw, fallback={
            'overview': f'A focused starter plan for {career_title}.',
            'weeks': [
                {
                    'week': 'Week 1-2',
                    'focus': 'Foundations',
                    'skills': ['Core concepts', 'Tooling basics'],
                    'resources': [
                        {'name': 'Official docs / free intro course', 'type': 'free course', 'note': 'Cover basics daily'}
                    ],
                    'milestone': 'Complete a beginner project outline'
                },
                {
                    'week': 'Week 3-4',
                    'focus': 'Applied practice',
                    'skills': ['Hands-on project skills'],
                    'resources': [
                        {'name': 'Build a portfolio piece', 'type': 'project', 'note': 'Ship something small'}
                    ],
                    'milestone': 'Publish one portfolio artifact'
                },
                {
                    'week': 'Week 5-6',
                    'focus': 'Interview readiness',
                    'skills': ['Communication', 'Role-specific practice'],
                    'resources': [
                        {'name': 'Mock interviews & job descriptions', 'type': 'practice', 'note': 'Map skills to job posts'}
                    ],
                    'milestone': 'Ready a resume bullet list for the target role'
                }
            ],
            'milestones': [
                f'Understand core {career_title} concepts',
                'Ship one portfolio-worthy project',
                'Prepare for entry interviews'
            ]
        })
        save_learning_path(session['username'], career_title, path)
        return jsonify({'success': True, 'career_title': career_title, 'path': path})
    except Exception as e:
        print(f"Learning path error: {e}")
        return jsonify({'error': 'Failed to generate learning path'}), 500


# ---------------------------------------------------------------------------
# Resume analyzer
# ---------------------------------------------------------------------------
@app.route('/resume')
@login_required
def resume():
    quiz_results = get_user_quiz_context()
    matches = (quiz_results or {}).get('career_matches') or []
    default_role = matches[0]['title'] if matches and isinstance(matches[0], dict) else ''
    return render_template('resume.html', default_role=default_role)


@app.route('/api/resume_analyze', methods=['POST'])
@login_required
def api_resume_analyze():
    data = request.json or {}
    resume_text = (data.get('resume_text') or '').strip()
    target_role = (data.get('target_role') or '').strip()
    if not resume_text or not target_role:
        return jsonify({'error': 'resume_text and target_role are required'}), 400
    if len(resume_text) > 12000:
        return jsonify({'error': 'Resume text is too long (max ~12k characters).'}), 400

    prompt = (
        f"Analyze this resume for the target role: {target_role}.\n\n"
        f"RESUME:\n{resume_text}\n\n"
        "Return ONLY JSON:\n"
        "{\n"
        '  "match_score": 0-100,\n'
        '  "summary": "short overall assessment",\n'
        '  "missing_skills": ["skill1", "skill2"],\n'
        '  "edits": ["concrete edit 1", "edit 2", "edit 3", "edit 4", "edit 5"],\n'
        '  "improved_bullets": ["rewritten bullet 1", "rewritten bullet 2", "rewritten bullet 3"]\n'
        "}"
    )
    try:
        raw = call_ollama(prompt, system="You are an expert resume coach. Return only JSON.")
        result = parse_json_from_llm(raw, fallback={
            'match_score': 60,
            'summary': 'Solid foundation; tighten impact metrics and role-specific keywords.',
            'missing_skills': ['Role-specific keywords', 'Quantified outcomes'],
            'edits': [
                'Lead bullets with strong action verbs',
                'Add measurable impact where possible',
                f'Weave in keywords from {target_role} job posts',
                'Trim older or unrelated experience',
                'Add a short skills section tailored to the target role'
            ],
            'improved_bullets': [
                f'Delivered outcomes relevant to {target_role} by collaborating across teams and shipping improvements.',
                'Reduced process time by X% through a clearer workflow and better tooling.',
                'Owned a project end-to-end: scoped requirements, executed, and reported results to stakeholders.'
            ]
        })
        try:
            result['match_score'] = max(0, min(100, int(result.get('match_score', 0))))
        except (TypeError, ValueError):
            result['match_score'] = 0
        return jsonify({'success': True, 'analysis': result})
    except Exception as e:
        print(f"Resume analyze error: {e}")
        return jsonify({'error': 'Failed to analyze resume'}), 500


# ---------------------------------------------------------------------------
# Interview prep
# ---------------------------------------------------------------------------
@app.route('/interview')
@login_required
def interview():
    quiz_results = get_user_quiz_context()
    matches = (quiz_results or {}).get('career_matches') or []
    options = []
    for m in matches:
        if isinstance(m, dict):
            options.append(m.get('title'))
        else:
            options.append(str(m))
    for c in CAREERS:
        if c['title'] not in options:
            options.append(c['title'])
    return render_template(
        'interview.html',
        career_options=options,
        default_role=options[0] if options else ''
    )


@app.route('/api/interview_questions', methods=['POST'])
@login_required
def api_interview_questions():
    data = request.json or {}
    role = (data.get('role') or '').strip()
    if not role:
        return jsonify({'error': 'role is required'}), 400

    quiz_results = get_user_quiz_context()
    profile_context = format_profile_context(quiz_results)

    prompt = (
        f"Generate interview prep for the role: {role}.\n"
        f"Candidate profile: {profile_context}\n\n"
        "Return ONLY JSON:\n"
        "{\n"
        '  "questions": [\n'
        '    {"question": "...", "model_answer": "concise strong answer", "tips": "short tip"}\n'
        "  ]\n"
        "}\n"
        "Provide 8-10 questions mixing behavioral, technical/role, and situational."
    )
    try:
        raw = call_ollama(prompt, system="Return only JSON.")
        parsed = parse_json_from_llm(raw, fallback={'questions': []})
        questions = parsed.get('questions') or []
        if not questions:
            questions = [
                {
                    'question': f'Why do you want to work as a {role}?',
                    'model_answer': f'I enjoy the core work of {role} and want to grow through real impact.',
                    'tips': 'Connect motivation to skills and a recent example.'
                },
                {
                    'question': 'Tell me about a challenging project and what you learned.',
                    'model_answer': 'I owned a difficult delivery, communicated early, and shipped a usable result.',
                    'tips': 'Use STAR: Situation, Task, Action, Result.'
                }
            ]
        return jsonify({'success': True, 'role': role, 'questions': questions[:10]})
    except Exception as e:
        print(f"Interview questions error: {e}")
        return jsonify({'error': 'Failed to generate interview questions'}), 500


@app.route('/api/interview_feedback', methods=['POST'])
@login_required
def api_interview_feedback():
    data = request.json or {}
    role = (data.get('role') or '').strip()
    question = (data.get('question') or '').strip()
    answer = (data.get('answer') or '').strip()
    if not role or not question or not answer:
        return jsonify({'error': 'role, question, and answer are required'}), 400

    prompt = (
        f"Give short interview answer feedback for a {role} interview.\n"
        f"Question: {question}\n"
        f"Candidate answer: {answer}\n\n"
        "Return ONLY JSON:\n"
        "{\n"
        '  "clarity": "feedback on clarity",\n'
        '  "keywords": "missing or strong keywords",\n'
        '  "structure": "STAR / structure feedback",\n'
        '  "improved_answer": "a tighter rewritten answer",\n'
        '  "score": 0-100\n'
        "}"
    )
    try:
        raw = call_ollama(prompt, system="Be constructive and concise. Return only JSON.")
        feedback = parse_json_from_llm(raw, fallback={
            'clarity': 'Make the main point earlier.',
            'keywords': f'Add a few {role}-specific terms from the job description.',
            'structure': 'Use Situation → Action → Result.',
            'improved_answer': answer,
            'score': 70
        })
        try:
            feedback['score'] = max(0, min(100, int(feedback.get('score', 0))))
        except (TypeError, ValueError):
            feedback['score'] = 0
        return jsonify({'success': True, 'feedback': feedback})
    except Exception as e:
        print(f"Interview feedback error: {e}")
        return jsonify({'error': 'Failed to generate feedback'}), 500


# ---------------------------------------------------------------------------
# Profile
# ---------------------------------------------------------------------------
@app.route('/profile')
@login_required
def profile():
    try:
        username = session.get('username')
        user = get_user_details(username)
        category_scores, career_matches, profile_summary, ai_summary = load_quiz_results(username)

        if not category_scores:
            quiz_results = session.get('quiz_results') or {}
            category_scores = quiz_results.get('category_scores') or {
                'Creative': 0, 'Analytical': 0, 'Social': 0, 'Entrepreneurial': 0
            }
            career_matches = quiz_results.get('career_matches') or []
            profile_summary = quiz_results.get('profile_summary') or {
                'strengths': [], 'areas_for_growth': []
            }
            ai_summary = quiz_results.get('ai_summary')

        learning = load_learning_path(username)

        return render_template(
            'profile.html',
            user=user,
            quiz_results={
                'category_scores': category_scores,
                'career_matches': career_matches,
                'profile_summary': profile_summary,
                'ai_summary': ai_summary
            },
            learning_path=learning
        )
    except Exception as e:
        print(f"Error in profile route: {e}")
        flash('An error occurred while loading your profile', 'error')
        return redirect(url_for('app_home'))


@app.context_processor
def inject_user():
    def is_logged_in():
        return 'username' in session
    return dict(is_logged_in=is_logged_in, ollama_model=OLLAMA_MODEL)


if __name__ == '__main__':
    port = int(os.environ.get("PORT", 10000))
    app.run(host='0.0.0.0', port=port, debug=False)
