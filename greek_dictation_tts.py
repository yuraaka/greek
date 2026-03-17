#!/usr/bin/env python3
"""
Генератор аудио-диктантов по греческому языку.

Принимает произвольный греческий текст, разбивает на предложения,
озвучивает каждое с настраиваемыми паузами между ними.

Зависимости:
  pip install gTTS pydub

Также нужен ffmpeg:
  Ubuntu/Debian: sudo apt install ffmpeg
  macOS:         brew install ffmpeg

Для espeak-режима:
  Ubuntu/Debian: sudo apt install espeak-ng
  macOS:         brew install espeak

Использование:

  # Текст из файла
  python greek_dictation_tts.py -f dictation.txt

  # Текст прямо в командной строке
  python greek_dictation_tts.py -t "Κάθε πρωί ξυπνάω στις επτά. Πίνω τον καφέ μου."

  # Текст через stdin (pipe)
  echo "Γεια σας. Πώς είστε;" | python greek_dictation_tts.py

  # С настройками
  python greek_dictation_tts.py -f text.txt --pause 8000 --speed 0.8 --repeat 2

  # Офлайн через espeak
  python greek_dictation_tts.py -f text.txt --engine espeak --espeak-wpm 100
"""

import argparse
import os
import re
import sys
import subprocess
import tempfile


# ─── Утилиты ──────────────────────────────────────────────────────────

def split_into_phrases(text: str, max_words: int = 3, nlp=None) -> list[dict]:
    """
    Разбивает текст на короткие осмысленные фразы для диктанта.

    Стратегия (два прохода):
      1. Разрезаем предложение на клаузы (по союзам, запятым)
      2. Длинные клаузы дробим на фразы по границам предлогов/артиклей

    max_words — макс. значимых слов. Служебные слова (артикли, предлоги,
    частицы, союзы, клитики) не считаются. Используются словарные списки
    вместо POS-тегов spacy (греческая модель часто ошибается в POS).
    """
    if nlp is None:
        try:
            import spacy
            nlp = spacy.load("el_core_news_sm")
        except (ImportError, OSError):
            print("❌ Нужен spacy + греческая модель:")
            print("   pip install spacy")
            print("   python -m spacy download el_core_news_sm")
            sys.exit(1)

    # ── Словарные списки (надёжнее POS-тегов) ──

    # Служебные слова — не считаются при подсчёте значимых
    FUNC_WORDS = {
        # Артикли
        'ο', 'η', 'το', 'τον', 'την', 'τη', 'του', 'της', 'τους', 'τις',
        'τα', 'των', 'οι', 'ένας', 'ένα', 'μια', 'μία',
        # Определители
        'κάθε',
        # Стяжённые предлог+артикль
        'στο', 'στη', 'στον', 'στην', 'στα', 'στις', 'στους',
        # Простые предлоги
        'από', 'για', 'με', 'σε',
        # Частицы
        'να', 'θα', 'δεν', 'μην', 'δε', 'μη', 'ας',
        # Клитические местоимения
        'μου', 'σου', 'του', 'της', 'μας', 'σας',
        # Союзы (сочинительные)
        'και', 'ή', 'ούτε', 'μήτε',
        # Союзы (подчинительные) — начинают клаузу, но не несут лексич. смысла
        'αλλά', 'όταν', 'γιατί', 'επειδή', 'ότι', 'που', 'ενώ', 'αν',
        'όμως', 'ωστόσο', 'μολονότι', 'αφού', 'αφότου', 'ώστε', 'μήπως',
        'εάν', 'ώσπου', 'καθώς', 'μόλις',
        # Связка
        'είναι', 'ήταν',
        # Аппроксимативные наречия
        'περίπου', 'σχεδόν',
    }

    # Слова, начинающие новую клаузу (разрез ПЕРЕД ними)
    CLAUSE_STARTERS = {
        'αλλά', 'όταν', 'γιατί', 'επειδή', 'ότι', 'που', 'ενώ', 'αν',
        'όμως', 'ωστόσο', 'μολονότι', 'αφού', 'αφότου', 'ώστε', 'μήπως',
        'εάν', 'ώσπου', 'καθώς', 'μόλις',
    }

    # Предлоги (для определения границ фраз)
    PREP_SET = {
        'από', 'στο', 'στη', 'στον', 'στην', 'στα', 'στις', 'στους',
        'για', 'με', 'σε', 'χωρίς', 'μέχρι', 'μετά', 'πριν',
        'κατά', 'προς', 'αντί', 'υπό', 'παρά', 'ως', 'περί', 'κοντά',
    }

    # Артикли (для определения границ фраз)
    ARTICLE_SET = {
        'ο', 'η', 'το', 'τον', 'την', 'τη', 'του', 'της', 'τους', 'τις',
        'τα', 'των', 'οι', 'ένας', 'ένα', 'μια', 'μία',
    }

    # Клитические местоимения (не являются границей фразы)
    CLITIC_PRON = {
        'μου', 'σου', 'του', 'της', 'μας', 'σας', 'τους', 'με', 'σε',
    }

    def _clean(tok):
        return tok.text.lower().rstrip(',;:.!?·')

    def sig(toks):
        """Число значимых слов (по словарю, не по POS)."""
        return sum(1 for t in toks
                   if _clean(t) not in FUNC_WORDS and t.pos_ != 'PUNCT')

    def verb_like(tok):
        """Определяет глагол даже при ошибке POS-тега spacy."""
        if tok.pos_ in ('VERB', 'AUX'):
            return True
        w = tok.text.lower()
        return len(w) > 2 and (w.endswith('ω') or w.endswith('ώ'))

    def clause_split(tokens):
        """Разрезаем список токенов на клаузы."""
        if not tokens:
            return []

        clauses = []
        current = []

        for i, tok in enumerate(tokens):
            word = _clean(tok)

            # Правило 1: перед союзами-стартерами клауз
            if word in CLAUSE_STARTERS and current and sig(current) >= 2:
                clauses.append(current)
                current = [tok]
                continue

            # Правило 2: «και» перед глагольной группой
            if word == 'και' and current and sig(current) >= 2:
                has_verb = False
                for j in range(i + 1, min(i + 4, len(tokens))):
                    if verb_like(tokens[j]):
                        has_verb = True
                        break
                    tj = _clean(tokens[j])
                    if tj not in FUNC_WORDS and tokens[j].pos_ != 'PUNCT' \
                       and tokens[j].pos_ != 'ADV':
                        break
                if has_verb:
                    clauses.append(current)
                    current = [tok]
                    continue

            # Правило 3: после запятой (запятая остаётся в текущей фразе),
            # но не перед союзом-стартером (он сам разрежет)
            if tok.text == ',' and current and sig(current) >= 2:
                if i + 1 < len(tokens):
                    next_w = _clean(tokens[i + 1])
                    if next_w in CLAUSE_STARTERS:
                        current.append(tok)
                        continue
                current.append(tok)
                clauses.append(current)
                current = []
                continue

            current.append(tok)

        if current:
            clauses.append(current)
        return clauses

    def phrase_split(tokens, max_sig):
        """Дробим клаузу на фразы, если в ней > max_sig значимых слов."""
        if sig(tokens) <= max_sig:
            return [tokens]

        best_score = (-999, -999)
        best_i = None

        for i in range(1, len(tokens)):
            tok = tokens[i]
            word = _clean(tok)
            left_sig = sig(tokens[:i])
            right_sig = sig(tokens[i:])

            if left_sig < 2 or right_sig < 1:
                continue

            # Бонус за структурную границу (словарь + POS как fallback)
            if word in PREP_SET or tok.pos_ == 'ADP':
                bonus = 3
            elif word in ARTICLE_SET or tok.pos_ == 'DET':
                bonus = 2
            elif tok.pos_ == 'ADV':
                bonus = 1
            elif word in CLITIC_PRON:
                bonus = -2
            else:
                bonus = 0

            # Штраф за разрыв ADV+предлог (γύρω στις, κοντά σε, πάνω από)
            if i > 0 and tokens[i - 1].pos_ == 'ADV' \
               and (word in PREP_SET or tok.pos_ == 'ADP'):
                bonus -= 2

            balance = abs(left_sig - right_sig)
            score = (-balance + bonus, -abs(left_sig - max_sig))

            if score > best_score:
                best_score = score
                best_i = i

        if best_i is None:
            return [tokens]

        left = phrase_split(tokens[:best_i], max_sig)
        right = phrase_split(tokens[best_i:], max_sig)
        return left + right

    def merge_tiny(phrases):
        """Склеиваем фрагменты с 0 значимых слов к соседям."""
        if len(phrases) <= 1:
            return phrases

        merged = list(phrases)
        changed = True
        while changed:
            changed = False
            for i in range(len(merged)):
                if sig(merged[i]) < 1 and len(merged) > 1:
                    if i > 0:
                        merged[i - 1] = merged[i - 1] + merged[i]
                    else:
                        merged[1] = merged[i] + merged[1]
                    merged.pop(i)
                    changed = True
                    break
        return merged

    def tokens_to_text(tokens):
        text = ' '.join(t.text for t in tokens)
        return re.sub(r'\s+([,;:.!?·])', r'\1', text)

    # --- Основная логика ---

    sentence_parts = re.split(r'(?<=[.!?;·])\s+', text.strip())
    sentences = [s.strip() for s in sentence_parts if s.strip()]

    result = []

    for sent_text in sentences:
        doc = nlp(sent_text)
        tokens = list(doc)
        if not tokens:
            continue

        # Шаг 1: разрезаем на клаузы
        clauses = clause_split(tokens)

        # Шаг 2: длинные клаузы дробим на фразы
        all_phrases = []
        for clause in clauses:
            all_phrases.extend(phrase_split(clause, max_words))

        # Шаг 3: склеиваем пустые фрагменты
        all_phrases = merge_tiny(all_phrases)

        for i, phrase_tokens in enumerate(all_phrases):
            is_last = (i == len(all_phrases) - 1)
            result.append({
                "text": tokens_to_text(phrase_tokens),
                "end_of_sentence": is_last,
            })

    return result


def make_silence(duration_ms: int, sample_rate: int = 24000) -> "AudioSegment":
    """Создаёт тишину заданной длительности."""
    from pydub import AudioSegment
    return AudioSegment.silent(duration=duration_ms, frame_rate=sample_rate)


def change_speed(audio: "AudioSegment", speed: float) -> "AudioSegment":
    """Изменяет скорость воспроизведения (< 1.0 = медленнее)."""
    if abs(speed - 1.0) < 0.01:
        return audio
    sound_with_altered_frame_rate = audio._spawn(
        audio.raw_data,
        overrides={"frame_rate": int(audio.frame_rate * speed)}
    )
    return sound_with_altered_frame_rate.set_frame_rate(audio.frame_rate)


# ─── Движки TTS ───────────────────────────────────────────────────────

def tts_gtts(sentence: str, slow: bool = True) -> "AudioSegment":
    """Озвучивание через Google TTS (нужен интернет)."""
    from gtts import gTTS
    from pydub import AudioSegment
    import io

    tts = gTTS(text=sentence, lang='el', slow=slow)
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    return AudioSegment.from_mp3(buf)


def tts_espeak(sentence: str, speed_wpm: int = 110) -> "AudioSegment":
    """Озвучивание через espeak-ng (офлайн)."""
    from pydub import AudioSegment

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        cmd = [
            "espeak-ng", "-v", "el",
            "-s", str(speed_wpm),
            "-w", tmp_path,
            sentence
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            cmd[0] = "espeak"
            subprocess.run(cmd, capture_output=True, text=True, check=True)

        return AudioSegment.from_wav(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ─── Чтение текста ────────────────────────────────────────────────────

def read_input_text(args) -> str:
    """Читает текст из аргумента -t, файла -f или stdin."""
    if args.text:
        return args.text

    if args.file:
        path = args.file
        if not os.path.isfile(path):
            print(f"❌ Файл не найден: {path}")
            sys.exit(1)
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()

    # stdin (pipe)
    if not sys.stdin.isatty():
        return sys.stdin.read().strip()

    # Ничего не передано
    print("❌ Укажите текст одним из способов:")
    print('   python greek_dictation_tts.py -t "Γεια σας. Τι κάνετε;"')
    print("   python greek_dictation_tts.py -f dictation.txt")
    print('   echo "Γεια σας." | python greek_dictation_tts.py')
    sys.exit(1)


# ─── Генерация диктанта ──────────────────────────────────────────────

def calc_pause_ms(phrase_text: str, chars_per_min: float) -> int:
    """
    Вычисляет паузу для записи фразы в мс.

    chars_per_min — скорость письма в символах в минуту.
    Считаем только буквы и цифры (пробелы и знаки препинания «бесплатны»).

    Примеры при chars_per_min=40 (неторопливое письмо):
      «στο μπαλκόνι.»    = 11 букв → ~16.5с
      «Κάθε πρωί ξυπνάω» = 14 букв → ~21с
    """
    # Считаем только буквы (без пробелов и пунктуации)
    char_count = sum(1 for c in phrase_text if c.isalpha() or c.isdigit())
    # Минимум 2 секунды даже для очень короткой фразы
    pause = max(2000, int(char_count / chars_per_min * 60 * 1000))
    return pause


def generate_dictation(
    text: str,
    engine: str = "gtts",
    chars_per_min: float = 60,
    sentence_extra_ms: int = 4000,
    intro_pause_ms: int = 3000,
    speed: float = 0.9,
    repeat: int = 1,
    slow_gtts: bool = True,
    espeak_wpm: int = 110,
    max_words: int = 3,
    output_path: str = "dictation.mp3",
) -> str:
    """
    Структура аудио для каждого предложения:
      1. Фраза 1 → пауза (для записи)
      2. Фраза 2 → пауза (для записи)
      ...
      N. Фраза N → пауза (для записи)
      → Всё предложение целиком без пауз (нормальный темп, для проверки)
      → Доп. пауза sentence_extra_ms
    """
    from pydub import AudioSegment

    phrases = split_into_phrases(text, max_words=max_words)
    if not phrases:
        print("❌ Текст пустой или не содержит фраз.")
        sys.exit(1)

    n_sentences = sum(1 for p in phrases if p["end_of_sentence"])

    print(f"\n{'='*60}")
    print(f"  Фраз: {len(phrases)} (из {n_sentences} предложений)")
    print(f"  Макс. слов во фразе: {max_words}")
    print(f"  Движок: {engine}, скорость речи: {speed}x")
    print(f"  Скорость письма: {chars_per_min} букв/мин")
    print(f"  Доп. пауза в конце предложения: +{sentence_extra_ms}мс")
    print(f"  Повтор предложения целиком: да (нормальный темп)")
    if repeat > 1:
        print(f"  Повторов каждой фразы: {repeat}")
    print(f"{'='*60}")

    silence_intro = make_silence(intro_pause_ms)
    silence_after_sentence = make_silence(sentence_extra_ms)
    silence_before_replay = make_silence(1500)

    final_audio = silence_intro

    # Накапливаем текст текущего предложения для повтора целиком
    current_sentence_parts = []

    for i, phrase in enumerate(phrases):
        txt = phrase["text"]
        eos = phrase["end_of_sentence"]

        current_sentence_parts.append(txt)

        # Вычисляем паузу для этой фразы
        phrase_pause_ms = calc_pause_ms(txt, chars_per_min)
        char_count = sum(1 for c in txt if c.isalpha() or c.isdigit())

        marker = " ⏎" if eos else ""
        display = txt if len(txt) <= 55 else txt[:52] + "..."
        print(f"  [{i+1}/{len(phrases)}] {display}{marker}  ({char_count}б → {phrase_pause_ms/1000:.1f}с)")

        if engine == "gtts":
            audio = tts_gtts(txt, slow=slow_gtts)
        else:
            audio = tts_espeak(txt, speed_wpm=espeak_wpm)

        if speed < 1.0:
            audio = change_speed(audio, speed)

        # Пауза между повторами = 60% от паузы на запись
        silence_repeat = make_silence(int(phrase_pause_ms * 0.6))

        for r in range(repeat):
            final_audio += audio
            if r < repeat - 1:
                final_audio += silence_repeat

        # Пауза для записи
        final_audio += make_silence(phrase_pause_ms)

        # Конец предложения → повтор целиком в нормальном темпе
        if eos:
            full_sentence = ' '.join(current_sentence_parts)
            # Убираем двойные пробелы
            full_sentence = re.sub(r'\s+', ' ', full_sentence).strip()

            print(f"         ↻ повтор: {full_sentence[:60]}{'...' if len(full_sentence) > 60 else ''}")

            # Озвучиваем в нормальном темпе (slow=False, без замедления)
            if engine == "gtts":
                replay_audio = tts_gtts(full_sentence, slow=False)
            else:
                replay_audio = tts_espeak(full_sentence, speed_wpm=max(espeak_wpm, 140))

            final_audio += silence_before_replay
            final_audio += replay_audio
            final_audio += silence_after_sentence

            current_sentence_parts = []

    # ── Повтор всего текста целиком в конце ──
    final_audio += make_silence(3000)
    print(f"\n  ↻ Повтор всего текста целиком...")

    # Разбиваем на предложения и озвучиваем каждое с небольшой паузой
    all_sentences = re.split(r'(?<=[.!?;·])\s+', text.strip())
    all_sentences = [s.strip() for s in all_sentences if s.strip()]

    for sent in all_sentences:
        if engine == "gtts":
            sent_audio = tts_gtts(sent, slow=False)
        else:
            sent_audio = tts_espeak(sent, speed_wpm=max(espeak_wpm, 140))
        final_audio += sent_audio
        final_audio += make_silence(1500)  # Небольшая пауза между предложениями

    final_audio += make_silence(2000)

    final_audio.export(output_path, format="mp3", bitrate="128k")

    duration_sec = len(final_audio) / 1000

    # Подсчёт слов (буквенные слова, не числа и не пунктуация)
    word_count = sum(
        1 for w in re.findall(r'\S+', text)
        if re.search(r'[α-ωά-ώΑ-ΩΆ-Ώa-zA-Z]', w)
    )

    print(f"\n  ✅ Сохранено: {output_path}")
    print(f"  ⏱  Длительность: {int(duration_sec // 60)}:{int(duration_sec % 60):02d}")
    print(f"  📝 Слов в тексте: {word_count}")

    return output_path


# ─── CLI ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Генератор аудио-диктантов по греческому",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры:
  %(prog)s -t "Κάθε πρωί ξυπνάω. Πίνω καφέ."
  %(prog)s -f dictation.txt
  %(prog)s -f text.txt --cpm 30                  # медленное письмо (30 букв/мин)
  %(prog)s -f text.txt --cpm 60                  # быстрое письмо
  %(prog)s -f text.txt --speed 0.8 --repeat 2
  %(prog)s -f text.txt --max-words 4             # совсем короткие фразы
  %(prog)s -f text.txt --engine espeak --espeak-wpm 100
  echo "Γεια σας." | %(prog)s -o test.mp3
        """
    )

    # Источник текста
    src = parser.add_argument_group("Источник текста (один из)")
    src.add_argument(
        "-t", "--text", type=str, default=None,
        help='Текст в командной строке: -t "Γεια σας. Τι κάνετε;"'
    )
    src.add_argument(
        "-f", "--file", type=str, default=None,
        help="Путь к текстовому файлу (UTF-8): -f dictation.txt"
    )

    # Параметры TTS
    parser.add_argument(
        "--engine", choices=["gtts", "espeak"], default="gtts",
        help="TTS движок: gtts (онлайн) или espeak (офлайн). По умолч.: gtts"
    )
    parser.add_argument(
        "--cpm", type=float, default=60,
        help="Скорость письма в буквах/мин — определяет длину пауз. "
             "40=медленно, 60=средне, 80=быстро. По умолч.: 60"
    )
    parser.add_argument(
        "--sentence-extra", type=int, default=4000,
        help="Пауза после повтора предложения в мс. По умолч.: 4000"
    )
    parser.add_argument(
        "--intro-pause", type=int, default=3000,
        help="Пауза перед началом в мс. По умолч.: 3000"
    )
    parser.add_argument(
        "--speed", type=float, default=0.9,
        help="Множитель скорости речи (0.5–1.0). По умолч.: 0.9"
    )
    parser.add_argument(
        "--repeat", type=int, default=1,
        help="Сколько раз повторять каждую фразу. По умолч.: 1"
    )
    parser.add_argument(
        "--max-words", type=int, default=3,
        help="Макс. значимых слов во фразе (артикли/предлоги не считаются). По умолч.: 3"
    )
    parser.add_argument(
        "--espeak-wpm", type=int, default=110,
        help="Скорость espeak в словах/мин. По умолч.: 110"
    )
    parser.add_argument(
        "--no-slow", action="store_true",
        help="Отключить slow-режим gTTS (по умолч. включён)"
    )
    parser.add_argument(
        "-o", "--output", type=str, default="dictation.mp3",
        help="Выходной MP3-файл. По умолч.: dictation.mp3"
    )

    args = parser.parse_args()

    # Проверяем зависимости
    try:
        from pydub import AudioSegment
    except ImportError:
        print("❌ Нужен pydub: pip install pydub")
        sys.exit(1)

    if args.engine == "gtts":
        try:
            from gtts import gTTS
        except ImportError:
            print("❌ Нужен gTTS: pip install gTTS")
            sys.exit(1)
    else:
        r = subprocess.run(["espeak-ng", "--version"], capture_output=True)
        if r.returncode != 0:
            r = subprocess.run(["espeak", "--version"], capture_output=True)
            if r.returncode != 0:
                print("❌ Нужен espeak-ng: sudo apt install espeak-ng")
                sys.exit(1)

    # Читаем текст
    text = read_input_text(args)
    if not text:
        print("❌ Текст пустой.")
        sys.exit(1)

    print(f"\n🎙  Генератор аудио-диктантов")
    print(f"   Движок: {args.engine}, скорость речи: {args.speed}x")
    print(f"   Скорость письма: {args.cpm} букв/мин, макс. слов: {args.max_words}")

    generate_dictation(
        text=text,
        engine=args.engine,
        chars_per_min=args.cpm,
        sentence_extra_ms=args.sentence_extra,
        intro_pause_ms=args.intro_pause,
        speed=args.speed,
        repeat=args.repeat,
        slow_gtts=not args.no_slow,
        espeak_wpm=args.espeak_wpm,
        max_words=args.max_words,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
