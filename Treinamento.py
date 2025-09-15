import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import cv2
from tqdm import tqdm
import seaborn as sns
import gc
import pandas as pd

# TensorFlow e Keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, applications
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, LearningRateScheduler
from tensorflow.keras.optimizers import Adam, Nadam
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.mixed_precision import set_global_policy

# Configurações de performance
set_global_policy('mixed_float16')

# Configurações
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 35
DATA_PATH = r"C:\Users\d.a.vieira.da.silva\Desktop\treinamento\imagens"

class DataGenerator(keras.utils.Sequence):
    """Gerador de dados personalizado para carregar imagens sob demanda"""
    def __init__(self, image_paths, labels, batch_size=32, shuffle=True, augment=False):
        self.image_paths = image_paths
        self.labels = labels
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment
        self.indexes = np.arange(len(self.image_paths))
        self.on_epoch_end()
        
        # Data augmentation
        self.augmenter = ImageDataGenerator(
            rotation_range=20,
            width_shift_range=0.15,
            height_shift_range=0.15,
            shear_range=0.15,
            zoom_range=0.2,
            horizontal_flip=True,
            brightness_range=[0.9, 1.1],
            fill_mode='reflect'
        ) if augment else None

    def __len__(self):
        return int(np.floor(len(self.image_paths) / self.batch_size))

    def __getitem__(self, index):
        batch_indexes = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
        batch_paths = [self.image_paths[i] for i in batch_indexes]
        batch_labels = [self.labels[i] for i in batch_indexes]
        
        X = self._load_images(batch_paths)
        y = np.array(batch_labels, dtype=np.float32)
        
        return X, y

    def _load_images(self, paths):
        images = []
        for path in paths:
            try:
                img = cv2.imread(path)
                if img is None:
                    # Se a imagem não carregar, usar uma imagem preta como fallback
                    img = np.zeros((IMG_SIZE[0], IMG_SIZE[1], 3), dtype=np.uint8)
                else:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
                
                img = img.astype(np.float32) / 255.0
                
                # Aplicar CLAHE apenas se necessário
                if self.augment and np.random.random() > 0.3:
                    lab = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
                    l, a, b = cv2.split(lab)
                    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                    l = clahe.apply(l)
                    lab = cv2.merge((l, a, b))
                    img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
                
                images.append(img)
            except Exception as e:
                # Em caso de erro, usar imagem preta
                img = np.zeros((IMG_SIZE[0], IMG_SIZE[1], 3), dtype=np.float32)
                images.append(img)
        
        return np.array(images)

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indexes)

def create_image_paths_list(data_path):
    """Cria lista de caminhos de imagens e labels sem carregar as imagens"""
    classes = ['cat', 'dog']
    image_paths = []
    labels = []
    
    for class_name in classes:
        class_path = os.path.join(data_path, class_name)
        class_idx = classes.index(class_name)
        
        if not os.path.exists(class_path):
            print(f"Diretório não encontrado: {class_path}")
            continue
            
        image_files = [f for f in os.listdir(class_path) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        for img_name in tqdm(image_files, desc=f"Listando {class_name}"):
            img_path = os.path.join(class_path, img_name)
            image_paths.append(img_path)
            labels.append(class_idx)
    
    return image_paths, labels

def filter_valid_images(image_paths, labels):
    """Filtra imagens que podem ser abertas corretamente"""
    valid_paths = []
    valid_labels = []
    
    for path, label in tqdm(zip(image_paths, labels), desc="Verificando imagens", total=len(image_paths)):
        try:
            img = cv2.imread(path)
            if img is not None:
                valid_paths.append(path)
                valid_labels.append(label)
        except:
            continue
    
    return valid_paths, valid_labels

# Criar lista de caminhos em vez de carregar imagens
print("Criando lista de caminhos de imagens...")
image_paths, labels = create_image_paths_list(DATA_PATH)
print(f"Total de imagens encontradas: {len(image_paths)}")

if len(image_paths) == 0:
    print("Nenhuma imagem foi encontrada. Verifique o caminho do dataset.")
    exit()

# Filtrar apenas imagens válidas
print("Filtrando imagens válidas...")
image_paths, labels = filter_valid_images(image_paths, labels)
print(f"Imagens válidas após filtro: {len(image_paths)}")

if len(image_paths) == 0:
    print("Nenhuma imagem válida encontrada.")
    exit()

# Dividir índices em vez de dados
train_idx, test_idx = train_test_split(
    np.arange(len(image_paths)), 
    test_size=0.15, 
    random_state=42, 
    stratify=labels
)
train_idx, val_idx = train_test_split(
    train_idx, 
    test_size=0.15, 
    random_state=42, 
    stratify=[labels[i] for i in train_idx]
)

# Criar listas separadas para treino, validação e teste
train_paths = [image_paths[i] for i in train_idx]
train_labels = [labels[i] for i in train_idx]

val_paths = [image_paths[i] for i in val_idx]
val_labels = [labels[i] for i in val_idx]

test_paths = [image_paths[i] for i in test_idx]
test_labels = [labels[i] for i in test_idx]

print(f"Treino: {len(train_paths)}, Validação: {len(val_paths)}, Teste: {len(test_paths)}")

# Balanceamento de classes
class_weights = compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels)
class_weights = dict(enumerate(class_weights))
print(f"Pesos das classes: {class_weights}")

# Criar geradores de dados
train_generator = DataGenerator(train_paths, train_labels, batch_size=BATCH_SIZE, shuffle=True, augment=True)
val_generator = DataGenerator(val_paths, val_labels, batch_size=BATCH_SIZE, shuffle=False, augment=False)
test_generator = DataGenerator(test_paths, test_labels, batch_size=BATCH_SIZE, shuffle=False, augment=False)

# Verificar se os geradores estão funcionando
print("Testando geradores...")
try:
    X_batch, y_batch = train_generator[0]
    print(f"Batch shape: {X_batch.shape}, Labels shape: {y_batch.shape}")
except Exception as e:
    print(f"Erro no gerador: {e}")
    exit()

# Criar callbacks
def lr_schedule(epoch):
    if epoch < 10:
        return 0.001
    elif epoch < 20:
        return 0.0005
    else:
        return 0.0001

early_stopping = EarlyStopping(
    monitor='val_accuracy',
    patience=10,
    restore_best_weights=True,
    verbose=1,
    mode='max'
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=1e-6,
    verbose=1
)

checkpoint = ModelCheckpoint(
    'best_model.h5',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

lr_scheduler = LearningRateScheduler(lr_schedule, verbose=1)

# Criar modelo otimizado
def create_optimized_model():
    base_model = EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        pooling='avg'
    )
    
    base_model.trainable = False
    
    model = models.Sequential([
        layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        base_model,
        layers.Dropout(0.4),
        layers.Dense(128, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001)),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(1, activation='sigmoid', dtype='float32')
    ])
    
    return model, base_model

# Criar e compilar modelo
print("Criando modelo otimizado...")
model, base_model = create_optimized_model()

model.compile(
    optimizer=Nadam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy', 'precision', 'recall']
)

model.summary()

# Treinamento - REMOVIDOS OS ARGUMENTOS PROBLEMÁTICOS
print("Iniciando treinamento...")
history = model.fit(
    train_generator,
    epochs=20,
    validation_data=val_generator,
    class_weight=class_weights,
    callbacks=[early_stopping, reduce_lr, checkpoint, lr_scheduler],
    verbose=1
)

# Fine-tuning - REMOVIDOS OS ARGUMENTOS PROBLEMÁTICOS
print("Fine-tuning...")
base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy', 'precision', 'recall']
)

history_fine = model.fit(
    train_generator,
    epochs=15,
    validation_data=val_generator,
    class_weight=class_weights,
    callbacks=[early_stopping, reduce_lr, checkpoint],
    verbose=1
)

# Avaliação
print("Avaliando modelo...")
test_results = model.evaluate(test_generator, verbose=0)

print(f"\nResultados no conjunto de teste:")
print(f"Acurácia: {test_results[1]:.4f}")
print(f"Precision: {test_results[2]:.4f}")
print(f"Recall: {test_results[3]:.4f}")
print(f"F1-Score: {2 * (test_results[2] * test_results[3]) / (test_results[2] + test_results[3]):.4f}")

# Previsões
y_pred_proba = []
y_test_true = []

for i in range(len(test_generator)):
    X_batch, y_batch = test_generator[i]
    y_pred_batch = model.predict(X_batch, verbose=0)
    y_pred_proba.extend(y_pred_batch.flatten())
    y_test_true.extend(y_batch)

y_pred = (np.array(y_pred_proba) > 0.5).astype(int)

print("\nRelatório de Classificação:")
print(classification_report(y_test_true, y_pred, target_names=['cat', 'dog']))

# Visualizações
cm = confusion_matrix(y_test_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['cat', 'dog'], yticklabels=['cat', 'dog'])
plt.title('Matriz de Confusão')
plt.ylabel('Verdadeiro')
plt.xlabel('Predito')
plt.show()

# Salvar modelo
model.save('optimized_cat_dog_classifier.h5')
print("Modelo otimizado salvo como 'optimized_cat_dog_classifier.h5'")

# Liberar memória
gc.collect()