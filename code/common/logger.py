import sys, os, csv
from datetime import datetime

class Logger:
    def __init__(self, log_name, csv_name):
        self.log_path = f"../output/logs/{log_name}({datetime.now().strftime('%d-%m_%H:%M')})"
        self.csv_path = f"../output/data/{csv_name}({datetime.now().strftime('%d-%m')})"
        
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

        self._criar_csv()

    def _criar_csv(self):
        arquivo_vazio = (
            not os.path.exists(self.csv_path)
            or os.path.getsize(self.csv_path) == 0
        )

        if arquivo_vazio:
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                escritor = csv.writer(f)
                escritor.writerow([
                    "Tamanho amostra",
                    "Similaridade",
                    "Quantidade trocas",
                    "bits 1 antes",
                    "bits 1 dps",
                    "tempo_unico",
                    "Qtd erros",
                    "Texto original",
                    "Texto marcado",
                ])

    def salvar_dados(
        self,
        x,
        y,
        s,
        b1_prev,
        b1_post,
        erro,
        tempo_unico,
        texto_original,
        texto_marcado,
    ):
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            escritor = csv.writer(f)
            escritor.writerow([
                x,
                y,
                s,
                b1_prev,
                b1_post,
                tempo_unico,
                erro,
                texto_original,
                texto_marcado,
            ])

    def log(self, text):
        agora = datetime.now()

        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"[{agora:%Y-%m-%d %H:%M:%S}] {text}\n")
