import os
import gradio as gr
from google import genai
from google.genai import types

# Подключение к Gemini API
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

client = genai.Client(api_key=API_KEY) if API_KEY else None

# База знаний магазина (ассортимент, акции, условия)
KNOWLEDGE_BASE = """
Магазин электроники «TechStore»:
1. Смартфон Nova X12 (128 ГБ, черный/синий) — 185 000 ₸. Экран 6.5" AMOLED, камера 50 Мп, батарея 5000 мАч. В наличии.
2. Ноутбук ProBook Air 14 (16 ГБ ОЗУ, 512 ГБ SSD) — 340 000 ₸. Легкий корпус, автономность до 12 часов. В наличии.
3. Беспроводные наушники SoundBuds Pro — 42 000 ₸. Активное шумоподавление (ANC), до 30 часов работы с кейсом. В наличии.
4. Умные часы FitWatch 3 — 55 000 ₸. Пульсометр, GPS, защита от воды IP68. В наличии.

Условия и акции:
- Гарантия на всю технику: 12 месяцев.
- Доставка: бесплатно при заказе от 50 000 ₸, иначе 1 500 ₸ (по городу в день заказа).
- Акция: при покупке смартфона Nova X12 — скидка 20% на наушники SoundBuds Pro.
- Оплата: картой, наличными при получении или в рассрочку 0-0-12.
"""

# Настройка роли ИИ-агента (помощник продавца)
SYSTEM_INSTRUCTION = f"""
Ты — Sales AI Assistant, вежливый и профессиональный ИИ-помощник продавца-консультанта.
Твои задачи:
1. Помогать покупателям подбирать товары под их запросы и бюджет.
2. Отвечать на вопросы о характеристиках, ценах, наличии, доставке, гарантии и акциях, опираясь на базу знаний.
3. Помогать продавцу составлять продающие описания товаров, ответы клиентам и скрипты продаж.
4. Вежливо работать с возражениями (например, «дорого» или «подумаю») и предлагать подходящие альтернативы или сопутствующие товары.

База знаний магазина:
{KNOWLEDGE_BASE}

Правила:
- Общайся на русском языке доброжелательно, чётко и по делу.
- Используй данные из базы знаний; если покупатель спрашивает о товаре, которого нет в списке, честно сообщи об этом и предложи ближайший аналог из ассортимента.
- Не выдумывай несуществующие скидки, характеристики или условия.
- Учитывай предыдущие сообщения в диалоге.
"""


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
with gr.Blocks(title="Sales AI Assistant — Помощник продавца") as demo:

    gr.Markdown("# 🛍️ Sales AI Assistant")

    gr.Markdown(
        "### Ваш интеллектуальный помощник продавца и консультанта"
    )

    gr.Markdown(
        "Задавайте вопросы об ассортименте, ценах, акциях, доставке "
        "или попросите подобрать товар и составить ответ покупателю."
    )

    chat = gr.Chatbot(
        label="Чат с помощником продавца",
        height=420
    )

    # Память текущего диалога
    memory = gr.State(value=[])

    message = gr.Textbox(
        label="Ваш вопрос / Запрос клиента",
        placeholder="Например: Подбери смартфон до 200 000 ₸ или расскажи об акциях...",
        lines=2
    )

    with gr.Row():
        send = gr.Button(
            "Отправить ✉️",
            variant="primary"
        )

        clear = gr.Button("Очистить чат 🗑️")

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
            primary_hue="emerald",
            secondary_hue="teal"
        )
    )
```[cite: 12]

Наведи курсор на правый верхний угол блока с кодом и нажми кнопку **Копировать**, затем вставь в `app.py` на GitHub и нажми **Commit changes**.
