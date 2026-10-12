import subprocess
import sys

def run_command(command):
    """
    Запускает команду в оболочке и проверяет результат.
    """
    print(f"\n>>> Выполняю: {command}")
    try:
        # shell=True позволяет выполнять команды так, как они написаны в терминале
        result = subprocess.run(command, shell=True, check=True)
        print(f"<<< Команда '{command}' выполнена успешно.")
        return result
    except subprocess.CalledProcessError as e:
        print(f"!!! Ошибка при выполнении команды '{command}'.")
        print(f"Код возврата: {e.returncode}")
        sys.exit(1)

def main():
    print("Запуск пайплайна...")
    
    # 1. Генерация сидов (данных)
    run_command("go run main.go seed")
    
    # 2. Подготовка данных
    run_command("go run main.go prepare")
    
    # 3. Обучение модели на Python
    run_command("python python/compare_models.py")

    run_command("python python/plot_comparison.py")
    
    run_command("go build -o lab.exe .")
    
    print("\n✅ Весь пайплайн успешно завершен!")

if __name__ == "__main__":
    main()