import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np
import os
import pathlib

class AdaptiveFlowerClassifier:
    def __init__(self):
        self.model = None
        self.history = None
        self.img_height = 180
        self.img_width = 180
        self.class_names = []
    
    def discover_dataset_structure(self):
        """Descubrir automáticamente la estructura del dataset"""
        dataset_path = pathlib.Path.home() / '.keras' / 'datasets' / 'flower_photos'
        
        if not dataset_path.exists():
            print("❌ Dataset directory not found")
            return None
        
        print(f"🔍 Exploring dataset at: {dataset_path}")
        
        # Listar todo en el directorio
        all_items = list(dataset_path.iterdir())
        print(f"📁 Items in dataset directory: {len(all_items)}")
        
        # Encontrar directorios que podrían ser clases
        potential_classes = []
        for item in all_items:
            if item.is_dir():
                # Contar imágenes en este directorio
                image_files = list(item.glob('*.jpg')) + list(item.glob('*.jpeg')) + list(item.glob('*.png'))
                if image_files:
                    potential_classes.append({
                        'name': item.name,
                        'path': item,
                        'image_count': len(image_files)
                    })
        
        # Si no encontramos directorios con imágenes, buscar imágenes directamente
        if not potential_classes:
            print("📄 No class directories found, looking for images directly...")
            image_files = list(dataset_path.glob('*.jpg')) + list(dataset_path.glob('*.jpeg')) + list(dataset_path.glob('*.png'))
            if image_files:
                print(f"📸 Found {len(image_files)} images in root directory")
                # Crear una clase única
                potential_classes.append({
                    'name': 'flowers',
                    'path': dataset_path,
                    'image_count': len(image_files)
                })
        
        # Mostrar lo que encontramos
        print("📊 Discovered structure:")
        for cls in potential_classes:
            print(f"   📁 {cls['name']}: {cls['image_count']} images")
        
        return potential_classes
    
    def create_adapted_dataset(self):
        """Crear dataset adaptado a la estructura real"""
        discovered_classes = self.discover_dataset_structure()
        
        if not discovered_classes:
            raise ValueError("No valid dataset structure found!")
        
        # Usar los nombres descubiertos
        self.class_names = [cls['name'] for cls in discovered_classes]
        data_dir = discovered_classes[0]['path'].parent  # Directorio padre
        
        print(f"🎯 Using {len(self.class_names)} classes: {self.class_names}")
        
        # Crear datasets
        batch_size = 32
        
        train_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            validation_split=0.2,
            subset="training",
            seed=123,
            image_size=(self.img_height, self.img_width),
            batch_size=batch_size,
            label_mode='categorical'
        )
        
        val_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir,
            validation_split=0.2,
            subset="validation",
            seed=123,
            image_size=(self.img_height, self.img_width),
            batch_size=batch_size,
            label_mode='categorical'
        )
        
        print(f"✅ Training images: ~{tf.data.experimental.cardinality(train_ds).numpy() * batch_size}")
        print(f"✅ Validation images: ~{tf.data.experimental.cardinality(val_ds).numpy() * batch_size}")
        print(f"📊 Actual classes detected: {list(train_ds.class_names)}")
        
        return train_ds, val_ds
    
    def create_simple_effective_model(self):
        """Crear modelo simple pero efectivo"""
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(self.img_height, self.img_width, 3)),
            
            # Bloque 1
            tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.Dropout(0.25),
            
            # Bloque 2
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.Dropout(0.25),
            
            # Bloque 3
            tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.Dropout(0.25),
            
            # Clasificación
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(512, activation='relu'),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(len(self.class_names), activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_adaptive(self, epochs=20):
        """Entrenamiento adaptativo"""
        print("🚀 STARTING ADAPTIVE FLOWER CLASSIFIER TRAINING")
        print("="*60)
        
        try:
            # Cargar datos adaptados
            train_ds, val_ds = self.create_adapted_dataset()
            
            # Actualizar class_names con los reales detectados
            self.class_names = train_ds.class_names
            print(f"🎯 Final classes: {self.class_names}")
            
            # Crear modelo
            self.model = self.create_simple_effective_model()
            
            print("📋 Model Summary:")
            self.model.summary()
            
            # Callbacks simples
            callbacks = [
                tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
                tf.keras.callbacks.ModelCheckpoint(
                    'models/adaptive_flower_classifier.h5',
                    save_best_only=True,
                    monitor='val_accuracy'
                )
            ]
            
            # Entrenar
            print("🎯 Training model...")
            self.history = self.model.fit(
                train_ds,
                epochs=epochs,
                validation_data=val_ds,
                callbacks=callbacks,
                verbose=1
            )
            
            # Evaluar
            val_loss, val_accuracy = self.model.evaluate(val_ds, verbose=0)
            print(f"🎉 FINAL VALIDATION ACCURACY: {val_accuracy:.2%}")
            
            # Guardar
            self.model.save('models/adaptive_flower_classifier.h5')
            print("💾 Adaptive model saved")
            
            # Guardar información de las clases
            with open('models/class_names.txt', 'w') as f:
                for cls in self.class_names:
                    f.write(f"{cls}\n")
            
            return self.history
            
        except Exception as e:
            print(f"❌ Training failed: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def plot_training(self):
        """Graficar resultados"""
        if self.history is None:
            return
        
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(self.history.history['accuracy'], label='Training')
        plt.plot(self.history.history['val_accuracy'], label='Validation')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.plot(self.history.history['loss'], label='Training')
        plt.plot(self.history.history['val_loss'], label='Validation')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('adaptive_training.png')
        plt.show()

def main():
    os.makedirs('models', exist_ok=True)
    
    print("🌷 ADAPTIVE FLOWER CLASSIFIER")
    print("="*50)
    
    classifier = AdaptiveFlowerClassifier()
    history = classifier.train_adaptive(epochs=20)
    
    if history is not None:
        classifier.plot_training()
        print("✅ TRAINING COMPLETED!")
        print(f"🎯 Model trained on {len(classifier.class_names)} classes")
        print("🌐 Run: python app_english.py to test")
    else:
        print("❌ TRAINING FAILED!")

if __name__ == "__main__":
    main()