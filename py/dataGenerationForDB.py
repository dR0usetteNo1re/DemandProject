import random
from datetime import date, timedelta
import numpy as np
import pandas as pd
from faker import Faker
from sqlalchemy import create_engine, text
import psycopg2
from sqlalchemy.engine import URL

# ==========================================
# 1. НАСТРОЙКИ ПОДКЛЮЧЕНИЯ И ПАРАМЕТРЫ
# ==========================================

DB_CONFIG = {
    "drivername": "postgresql+psycopg2",
    "username": "postgres",
    "password": "4212",
    "host": "127.0.0.1",
    "port": 5432,
    "database": "postgres",
}

url = URL.create(**DB_CONFIG)
engine = create_engine(url, connect_args={"client_encoding": "utf8"})

# Быстрая проверка подключения с читаемым выводом ошибки Windows
try:
    with engine.connect() as conn:
        print("Успешное подключение к PostgreSQL!")
except UnicodeDecodeError as e:
    print("Ошибка подключения (текст от Windows):", e.object.decode("cp1251", errors="replace"))
    raise



START_DATE = date(2025, 1, 1)
END_DATE = date(2026, 12, 31)
NUM_PRODUCTS = 40
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
fake = Faker("ru_RU")
Faker.seed(RANDOM_SEED)

# ==========================================
# 2. ГЕНЕРАЦИЯ КАЛЕНДАРЯ (calendar_features)
# ==========================================
def generate_calendar(start_dt: date, end_dt: date) -> pd.DataFrame:
    # Российские праздничные и предпраздничные пиковые дни
    holidays = {
        (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8),
        (2, 23), (3, 8), (5, 1), (5, 9), (6, 12), (11, 4), (12, 30), (12, 31)
    }

    records = []
    curr = start_dt
    while curr <= end_dt:
        dow = curr.isoweekday()  # 1 = Пн, 7 = Вс
        month = curr.month
        if month in (12, 1, 2):
            season = "winter"
        elif month in (3, 4, 5):
            season = "spring"
        elif month in (6, 7, 8):
            season = "summer"
        else:
            season = "autumn"

        records.append({
            "cal_date": curr,
            "day_of_week": dow,
            "day_of_month": curr.day,
            "month_num": month,
            "is_weekend": dow in (6, 7),
            "is_holiday": (month, curr.day) in holidays,
            "season": season
        })
        curr += timedelta(days=1)

    return pd.DataFrame(records)


# ==========================================
# 3. ГЕНЕРАЦИЯ ТОВАРОВ (products)
# ==========================================
def generate_products(n: int) -> tuple[pd.DataFrame, dict]:
    categories_catalog = {
        "Молочная продукция": [
            "Молоко 3.2% 1л", "Кефир 2.5% 0.9л", "Творог 5% 200г",
            "Сметана 15% 300г", "Йогурт питьевой клубника", "Сыр Российский 200г",
            "Масло сливочное 82.5%", "Ряженка 4% 0.5л", "Сырок глазированный", "Сливки 10% 0.5л"
        ],
        "Напитки": [
            "Вода минеральная 1.5л", "Сок яблочный 1л", "Лимонад Дюшес 1.5л",
            "Холодный чай персик 1л", "Квас хлебный 1.5л", "Морс клюквенный 1л",
            "Энергетик классик 0.45л", "Вода без газа 0.5л", "Сок апельсиновый 1л", "Тархун 1.5л"
        ],
        "Бакалея": [
            "Макароны спагетти 450г", "Гречка ядрица 800г", "Рис круглозерный 800г",
            "Масло подсолнечное 1л", "Сахар-песок 1кг", "Мука пшеничная 2кг",
            "Овсяные хлопья Геркулес", "Чай черный 100 пакетиков", "Кофе растворимый 95г", "Соль поваренная 1кг"
        ],
        "Кондитерские изделия": [
            "Печенье овсяное 300г", "Шоколад молочный 90г", "Зефир ванильный 250г",
            "Вафли шоколадные 200г", "Пряники тульские 140г", "Конфеты шоколадные 250г",
            "Мармелад жевательный 150г", "Рулет бисквитный 200г", "Батончик с орехами 50г", "Халва подсолнечная 250г"
        ]
    }

    products_list = []
    meta_params = {}  # Внутренние параметры для симулятора спроса (базовый спрос и волатильность)

    idx = 1
    for category, items in categories_catalog.items():
        for item_name in items:
            if idx > n:
                break
            unit_cost = round(random.uniform(35.0, 350.0), 2)
            # Срок доставки от 2 до 7 дней в зависимости от категории
            lead_time = random.choice([2, 3, 4, 5, 7])
            min_order = random.choice([5, 10, 12, 20])

            products_list.append({
                "sku_code": f"SKU-{idx:04d}",
                "name": item_name,
                "category": category,
                "lead_time_days": lead_time,
                "min_order_qty": min_order,
                "unit_cost": unit_cost,
                "is_active": True
            })

            # Скрытые параметры истинного спроса для генерации
            meta_params[idx] = {
                "base_demand": random.uniform(6.0, 32.0),  # Средние продажи в день
                "trend_slope": random.uniform(-0.003, 0.008)  # Небольшой годовой тренд
            }
            idx += 1

    return pd.DataFrame(products_list), meta_params


# ==========================================
# 4. СИМУЛЯЦИЯ ПРОДАЖ И СКЛАДСКИХ ОСТАТКОВ
# ==========================================
def simulate_sales_and_inventory(
    calendar_df: pd.DataFrame,
    products_df: pd.DataFrame,
    meta_params: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sales_records = []
    inventory_records = []

    num_days = len(calendar_df)
    dates = calendar_df["cal_date"].tolist()

    for _, prod in products_df.iterrows():
        pid = int(prod["product_id"])
        category = prod["category"]
        lead_time = int(prod["lead_time_days"])
        min_order = int(prod["min_order_qty"])
        base_price = round(float(prod["unit_cost"]) * random.uniform(1.25, 1.45), 2)

        base_demand = meta_params[pid]["base_demand"]
        trend_slope = meta_params[pid]["trend_slope"]

        # Начальный остаток на складе (запас примерно на 10 дней)
        stock_on_hand = int(base_demand * 10)
        # Очередь заказов в пути: список кортежей (дата_прихода, количество)
        deliveries_pipeline = []

        # Генерируем промо-периоды (акции длятся по 5-7 дней раз в 1.5-2 месяца)
        promo_days = set()
        day_cursor = random.randint(5, 25)
        while day_cursor < num_days:
            promo_len = random.randint(5, 7)
            for d in range(day_cursor, min(day_cursor + promo_len, num_days)):
                promo_days.add(d)
            day_cursor += random.randint(35, 60)

        for day_idx, row in calendar_df.iterrows():
            curr_date = row["cal_date"]

            # 1. Приёмка товаров, которые доехали сегодня
            arrived_today = sum(qty for arr_date, qty in deliveries_pipeline if arr_date == curr_date)
            stock_on_hand += arrived_today
            deliveries_pipeline = [(d, q) for d, q in deliveries_pipeline if d > curr_date]

            # 2. Расчёт истинного покупательского спроса
            is_promo = day_idx in promo_days
            selling_price = round(base_price * 0.80, 2) if is_promo else base_price

            demand = base_demand + trend_slope * day_idx

            # Сезонность категорий
            if category == "Напитки" and row["season"] == "summer":
                demand *= 1.45
            elif category == "Напитки" and row["season"] == "winter":
                demand *= 0.75
            elif category == "Кондитерские изделия" and row["month_num"] == 12:
                demand *= 1.65
            elif category == "Кондитерские изделия" and row["season"] == "summer":
                demand *= 0.80

            # Нелинейный эффект выходных и акций (главная фишка для бустинга!)
            if row["is_weekend"] and is_promo:
                demand *= 2.30  # Синергия выходного дня и скидки
            elif is_promo:
                demand *= 1.60
            elif row["is_weekend"]:
                demand *= 1.30

            if row["is_holiday"]:
                demand *= 1.40

            # Добавляем случайный шум (распределение Пуассона)
            actual_demand = np.random.poisson(max(0.1, demand))

            # Фактические продажи не могут превышать остаток на складе
            qty_sold = min(actual_demand, stock_on_hand)
            stock_on_hand -= qty_sold

            # 3. Простая политика пополнения склада в прошлом (чтобы в базе были реалистичные остатки)
            in_transit_qty = sum(q for _, q in deliveries_pipeline)
            reorder_point = base_demand * (lead_time + 2)

            if (stock_on_hand + in_transit_qty) < reorder_point:
                target_stock = base_demand * (lead_time + 7)
                raw_order = max(min_order, int(target_stock - stock_on_hand - in_transit_qty))
                # Округляем до кратности min_order
                order_qty = int(np.ceil(raw_order / min_order) * min_order)
                arrival_date = curr_date + timedelta(days=lead_time)
                deliveries_pipeline.append((arrival_date, order_qty))
                in_transit_qty += order_qty

            sales_records.append({
                "sale_date": curr_date,
                "product_id": pid,
                "qty_sold": int(qty_sold),
                "selling_price": selling_price,
                "is_promo": is_promo
            })

            inventory_records.append({
                "snapshot_date": curr_date,
                "product_id": pid,
                "stock_on_hand": int(stock_on_hand),
                "in_transit_qty": int(in_transit_qty)
            })

    return pd.DataFrame(sales_records), pd.DataFrame(inventory_records)


# ==========================================
# 5. ЗАГРУЗКА В POSTGRESQL
# ==========================================
def main():
    print("1. Очистка старых данных в таблицах...")
    with engine.begin() as conn:
        conn.execute(text("""
            TRUNCATE TABLE order_recommendations, inventory_snapshots, daily_sales, products, calendar_features 
            RESTART IDENTITY CASCADE;
        """))

    print("2. Генерация календаря...")
    cal_df = generate_calendar(START_DATE, END_DATE)
    cal_df.to_sql("calendar_features", engine, if_exists="append", index=False)
    print(f"   Загружено дней: {len(cal_df)}")

    print("3. Генерация справочника товаров...")
    prod_df, meta_params = generate_products(NUM_PRODUCTS)
    prod_df.to_sql("products", engine, if_exists="append", index=False)
    # Считываем обратно с присвоенными БД product_id
    prod_db_df = pd.read_sql("SELECT * FROM products ORDER BY product_id", engine)

    print(f"   Загружено товаров: {len(prod_db_df)}")
    print("4. Симуляция продаж и движения остатков за 2 года...")
    sales_df, inv_df = simulate_sales_and_inventory(cal_df, prod_db_df, meta_params)
    print("5. Запись продаж и остатков в PostgreSQL (может занять 5-10 секунд)...")
    sales_df.to_sql("daily_sales", engine, if_exists="append", index=False, chunksize=5000)
    inv_df.to_sql("inventory_snapshots", engine, if_exists="append", index=False, chunksize=5000)
    print(f"   Готово! Записано строк продаж: {len(sales_df)}, снимков остатков: {len(inv_df)}")
    print("   Проверьте витрину запросом: SELECT * FROM v_ml_training_base LIMIT 10;")

main()