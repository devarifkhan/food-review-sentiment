"""
Synthetic food-review sentiment dataset generator.

Three classes (900 samples total, 300 per class):
  0 = negative   1 = neutral   2 = positive

Fully reproducible via a fixed random seed.
"""

import random
import pandas as pd
from sklearn.model_selection import train_test_split

FOODS = [
    "biryani", "burger", "pizza", "pasta", "sushi", "curry",
    "fried rice", "tacos", "ramen", "pad thai", "steak", "grilled chicken",
    "soup", "salad", "sandwich", "noodles", "kebab", "fish and chips",
    "dumplings", "spring rolls",
]

POSITIVE_TEMPLATES = [
    "The {food} was absolutely amazing! Perfectly cooked and so fresh.",
    "I loved the {food} here — best I've ever had in this city.",
    "Outstanding {food}! Rich flavours and a generous portion.",
    "The {food} exceeded all my expectations. Will definitely order again.",
    "Incredible {food}! The spices were perfectly balanced.",
    "Fantastic {food}, loved every single bite. Highly recommend.",
    "The {food} was cooked to perfection. Absolutely delicious.",
    "Best {food} in town! Fresh ingredients and an amazing taste.",
    "Brilliant {food}! Staff were friendly and service was quick.",
    "The {food} was heavenly. Five stars without any hesitation.",
    "Loved this place! The {food} was fresh and full of flavour.",
    "Exceptional {food}! The presentation was beautiful too.",
    "The {food} tasted homemade and absolutely wonderful.",
    "Great quality {food} at a great price. Cannot ask for more.",
    "So glad I tried the {food} here. Absolutely worth every penny.",
]

NEGATIVE_TEMPLATES = [
    "The {food} was cold and tasteless. Very disappointing experience.",
    "Terrible {food}. Not fresh at all and way overpriced.",
    "I was really let down by the {food} here.",
    "The {food} looked nothing like the picture. Awful experience.",
    "Stale {food} and rude staff. Would not recommend to anyone.",
    "The {food} was undercooked and had absolutely no flavour.",
    "Very unhappy with the {food}. Complete waste of money.",
    "The {food} tasted like it was made hours ago. Never coming back.",
    "Horrible {food}! Arrived cold and the portion was tiny.",
    "Do not order the {food} here. Completely inedible.",
    "The {food} was soggy and bland. Worst meal I have had in a long time.",
    "Waited over an hour for the {food} and it was still wrong.",
    "The {food} made me feel sick. Poor quality ingredients.",
    "Overcooked {food} with zero seasoning. Wasted my money.",
    "Extremely disappointed with the {food}. Not what was advertised at all.",
]

NEUTRAL_TEMPLATES = [
    "The {food} was decent, nothing special but not bad either.",
    "Average {food}. Gets the job done but will not blow your mind.",
    "The {food} was okay. Expected a bit more given the price.",
    "Standard {food}. Nothing extraordinary but edible.",
    "The {food} was fine. Delivery was on time at least.",
    "Ordinary {food}. Taste was acceptable but not really memorable.",
    "The {food} was alright. Portion size was adequate.",
    "Meh experience. The {food} was mediocre but I have had worse.",
    "The {food} was passable. Service was neither great nor terrible.",
    "Pretty average {food}. Filled me up so I cannot complain much.",
    "The {food} was so-so. Might try a different restaurant next time.",
    "Nothing impressive about the {food}, but nothing terrible either.",
    "The {food} was okay, maybe a 6 out of 10. Room for improvement.",
    "Typical {food}. Does exactly what it says on the tin.",
    "The {food} was acceptable for the price point.",
]


def _generate_samples(templates: list, label: int, n_per_template: int = 20, seed: int = 42) -> list:
    random.seed(seed)
    samples = []
    for template in templates:
        for _ in range(n_per_template):
            text = template.format(food=random.choice(FOODS))
            samples.append({"text": text, "label": label})
    return samples


def load_food_review_dataset(
    val_size: float = 0.1,
    test_size: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Build a stratified train / val / test split from the synthetic dataset.

    Returns:
        (train_df, val_df, test_df) — each with columns ['text', 'label']
    """
    positive = _generate_samples(POSITIVE_TEMPLATES, label=2, n_per_template=20, seed=seed)
    negative = _generate_samples(NEGATIVE_TEMPLATES, label=0, n_per_template=20, seed=seed + 1)
    neutral  = _generate_samples(NEUTRAL_TEMPLATES,  label=1, n_per_template=20, seed=seed + 2)

    df = (
        pd.DataFrame(positive + negative + neutral)
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )

    train_val, test_df = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=seed
    )
    train_df, val_df = train_test_split(
        train_val,
        test_size=val_size / (1 - test_size),
        stratify=train_val["label"],
        random_state=seed,
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


if __name__ == "__main__":
    train, val, test = load_food_review_dataset()
    print(f"Train : {len(train):>4}  |  Val : {len(val):>4}  |  Test : {len(test):>4}")
    print(f"Label distribution (train):\n{train['label'].value_counts().sort_index()}")
