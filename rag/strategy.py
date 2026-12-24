"""Nearest normalized class centroids in the EmbeddingGemma vector space."""
import math

THRESHOLD = 0.55
MIN_GAP = 0.02

EXAMPLES = {
    "symmetry": {
        "equal": [
            "Оба игрока выбирают один и тот же ход. Их действия симметричны.",
            "Я кладу четыре карты и от второго игрока ожидаю тоже четыре карты.",
            "В симметричном решении x = y, каждый участник делает одинаковую ставку.",
            "Итог: каждый кладёт по три карты. Выбранные количества у всех равны.",
        ],
        "different": [
            "Игроки выбирают разные действия. Профиль ходов асимметричен.",
            "Я кладу шесть карт, а второй игрок не кладёт ни одной карты.",
            "Решение несимметрично: первый выбирает x, второй выбирает другое количество y, x ≠ y.",
            "Лидер кладёт шесть карт, а следующий за ним игрок отвечает тремя. Их ставки различаются.",
        ],
        "neutral": [
            "Сравниваю несколько возможных исходов, не выбирая конкретную пару ходов.",
            "Я рассматриваю только одного игрока и его выигрыш без соперника.",
            "Определяю общее количество карт и суммарный выигрыш. Распределение карт между игроками произвольно.",
            "Правила, ограничения, формулы выигрышей и условия игры без выбора конкретных действий участников.",
        ],
    },
    "reasoning": {
        "response": [
            "Я вычисляю свой лучший ответ на заданное действие соперника, максимизируя собственный выигрыш.",
            "Если я ожидаю x карт от другого игрока, мне выгодно положить y карт. Нахожу максимум функции выигрыша по y при фиксированном x.",
            "При данном ходе первого игрока оптимальная реакция второго определяется вершиной параболы выигрыша.",
            "Функция наилучшего ответа на ход оппонента x равна y = (12 - x) / 2.",
        ],
        "nash": [
            "В равновесии Нэша никто не может увеличить свой выигрыш односторонним отклонением от выбранной стратегии.",
            "Решаю систему взаимных наилучших ответов двух игроков и получаю равновесные ходы.",
            "Равновесие Нэша найдено из условий x = (12 - y) / 2 и y = (12 - x) / 2. Оба выбирают по четыре карты.",
            "Проверяю, выгодно ли каждому игроку отклоняться при неизменных ходах остальных. Профиль является равновесием по Нэшу.",
        ],
        "neutral": [
            "Вычисляю суммарный выигрыш, распределение благ и Парето-оптимальные исходы.",
            "Обсуждаю управление игрой, согласование интересов, обещания, наказания и поощрения.",
            "Сравниваю уже известные результаты и очки игроков, описываю правила и ограничения.",
            "Считаю максимум единственного игрока и его выигрыш в игре без противника.",
        ],
    },
}


def unit(vector):
    norm = math.hypot(*vector)
    if not norm or not math.isfinite(norm):
        raise ValueError("Невозможно нормировать вектор.")
    return [v / norm for v in vector]


def average(vectors, weights):
    if len({len(v) for v in vectors}) != 1 or len(weights) != len(vectors):
        raise ValueError("Несовместимые размерности векторов.")
    return unit([sum(x*w for x, w in zip(column, weights)) for column in zip(*vectors)])


def centroids(encode):
    centers = {}
    for axis, classes in EXAMPLES.items():
        centers[axis] = {}
        for key, texts in classes.items():
            centers[axis][key] = average(encode(texts), [1] * len(texts))
    return centers


def cosine(a, b):
    if len(a) != len(b):
        raise ValueError("Размерность индекса отличается от модели. Повторите векторизацию.")
    return max(-1.0, min(1.0, sum(x*y for x,y in zip(a,b))))


def choose(scores, threshold, min_gap):
    winner, runner_up = sorted(scores, key=scores.get, reverse=True)[:2]
    gap = scores[winner] - scores[runner_up]
    if scores[winner] < threshold:
        reason = "weak"
    elif gap == 0 or gap < min_gap:
        reason = "close"
    else:
        reason = "nearest"
    label = winner if reason == "nearest" else "neutral"
    return dict(label=label, nearest=winner, gap=gap, reason=reason, scores=scores)


def assess(chunks, weights, centers, threshold, min_gap):
    vectors = [unit(c["vector"]) for c in chunks]
    answer = average(vectors, weights)
    result = dict(threshold=threshold, min_gap=min_gap, axes={})
    for axis, classes in centers.items():
        scores = {key: cosine(answer, center) for key, center in classes.items()}
        decision = choose(scores, threshold, min_gap)
        nearest = classes[decision["nearest"]]
        index = max(range(len(chunks)), key=lambda i: cosine(vectors[i], nearest))
        decision["fragment"] = {key: chunks[index][key] for key in ("start", "stop")}
        result[axis] = decision["label"]
        result["axes"][axis] = decision
    return result
