
import pandas as pd
import matplotlib.pyplot as plt


# Загрузка результатов экспериментов
def load_results(filename="test_results.csv"):
    return pd.read_csv(filename)


# Формирование сводной таблицы
def create_summary(data):
    summary = (
        data.groupby("Алгоритм")
        .agg({
            "Время, мс": "mean",
            "Память, КБ": "mean",
            "Раскрыто вершин": "mean",
            "Отклонение, %": "mean"
        })
        .reset_index()
    )

    return summary.round(3)


# Сравнение времени выполнения алгоритмов
def plot_execution_time(data):
    summary = create_summary(data)

    plt.figure(figsize=(10, 6))

    plt.bar(
        summary["Алгоритм"],
        summary["Время, мс"]
    )

    plt.title("Сравнение времени выполнения алгоритмов")
    plt.xlabel("Алгоритм")
    plt.ylabel("Время, мс")

    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig("execution_time.png")
    plt.show()


# Сравнение количества раскрытых вершин
def plot_expanded_vertices(data):
    summary = create_summary(data)

    plt.figure(figsize=(10, 6))

    plt.bar(
        summary["Алгоритм"],
        summary["Раскрыто вершин"]
    )

    plt.title("Сравнение количества раскрытых вершин")
    plt.xlabel("Алгоритм")
    plt.ylabel("Количество вершин")

    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig("expanded_vertices.png")
    plt.show()


# Сравнение отклонения длины пути
def plot_path_deviation(data):
    summary = create_summary(data)

    plt.figure(figsize=(10, 6))

    plt.bar(
        summary["Алгоритм"],
        summary["Отклонение, %"]
    )

    plt.title("Отклонение длины пути от оптимального")
    plt.xlabel("Алгоритм")
    plt.ylabel("Отклонение, %")

    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig("path_deviation.png")
    plt.show()


# Основной запуск анализа
if __name__ == "__main__":
    results = load_results()

    print("Сводная таблица:")
    print(create_summary(results).to_string(index=False))

    plot_execution_time(results)
    plot_expanded_vertices(results)
    plot_path_deviation(results)
