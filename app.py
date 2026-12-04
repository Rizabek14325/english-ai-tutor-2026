
import os
import gradio as gr
from google import genai
from google.genai import types

# Подключение к Gemini API
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

client = genai.Client(api_key=API_KEY) if API_KEY else None

# Настройка роли ИИ-агента
SYSTEM_INSTRUCTION = (
    "Ты English AI Tutor — помощник по изучению английского языка. "
    "Помогай студентам разбирать грамматику, переводить слова "
    "и составлять предложения на английском. "
    "Объясняй правила по-русски простыми словами. "
    "Приводи короткие примеры на английском с переводом. "
    "Если пользователь делает ошибку, вежливо исправляй её. "
    "Учитывай предыдущие сообщения в беседе. "
    "Не придумывай факты и источники."
)


# Обработка сообщения пользователя
def answer_question(message, memory):
    question = (message or "").strip()
    memory = list(memory or [])

    if not question:
        return memory, memory, ""

    if client is None:
        answer = "Не настроен ключ GEMINI_API_KEY."
    else:
        try:
            contents = []

            # Передаём историю диалога
            for item in memory[-16:]:
                role = item["role"]
                text = item["content"]

                contents.append(
                    types.Content(
                        role="model" if role == "assistant" else "user",
                        parts=[types.Part(text=text)]
                    )
                )

            # Добавляем новый вопрос
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part(text=question)]
                )
            )

            # Получаем ответ Gemini
            response = client.models.generate_content(
                model=MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.5
                )
            )

            answer = response.text or "Не удалось получить ответ."

        except Exception as error:
            print("Ошибка Gemini:", repr(error))
            answer = (
                "Не удалось получить ответ. "
                "Проверьте настройки Gemini API."
            )

    # Сохраняем историю
    new_memory = memory + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer}
    ]

    return new_memory, new_memory, ""


# Очистка чата
def clear_chat():
    return [], [], ""


# Создание веб-страницы
with gr.Blocks(title="English AI Tutor") as demo:

    gr.Markdown("# 📚 English AI Tutor")

    gr.Markdown(
        "### Your personal English learning assistant"
    )

    gr.Markdown(
        "Изучай английский язык с помощью искусственного интеллекта. "
        "Задавай вопросы о грамматике, словах и переводе."
    )

    chat = gr.Chatbot(
        label="English Practice Chat",
        height=420
    )

    # Память текущего диалога
    memory = gr.State(value=[])

    message = gr.Textbox(
        label="Ваш вопрос / Your question",
        placeholder="Например: Объясни Present Simple...",
        lines=2
    )

    with gr.Row():
        send = gr.Button(
            "Send Message ✉️",
            variant="primary"
        )

        clear = gr.Button("Clear Chat 🗑️")

    send.click(
        answer_question,
        inputs=[message, memory],
        outputs=[chat, memory, message]
    )

    message.submit(
        answer_question,
        inputs=[message, memory],
        outputs=[chat, memory, message]
    )

    clear.click(
        clear_chat,
        outputs=[chat, memory, message]
    )


# Запуск веб-приложения на Render
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "10000")),
        theme=gr.themes.Soft(
            primary_hue="indigo",
            secondary_hue="blue"
        )
    )
