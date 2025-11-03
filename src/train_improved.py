import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np
import os
import pathlib

class FastFlowerClassifier:
    def __init__(self):
        self.model = None
        self.history = None
        self.class_names = ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips']
        self.img_height = 128  # Reducir tamaño para mayor velocidad
        self.img_width = 128
        self.batch_size = 16   # Batch más pequeño para menos memoria
    
    def load_data_fast(self):
        """Cargar datos optimizados para velocidad"""
        # Buscar dataset
        data_dir = pathlib.Path('../flower_photos')
        
        if not data_dir.exists():
            raise ValueError("Dataset not found!")
        
        print("📥 Creating optimized datasets...")
        
        # Data augmentation para entrenamiento
        train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            validation_split=0.2
        )
        
        # Solo rescale para validación
        val_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2
        )
        
        # Generadores de datos
        train_generator = train_datagen.flow_from_directory(
            data_dir,
            target_size=(self.img_height, self.img_width),
            batch_size=self.batch_size,
            subset='training',
            class_mode='categorical'
        )
        
        val_generator = val_datagen.flow_from_directory(
            data_dir,
            target_size=(self.img_height, self.img_width),
            batch_size=self.batch_size,
            subset='validation',
            class_mode='categorical'
        )
        
        print(f"✅ Training samples: {train_generator.samples}")
        print(f"✅ Validation samples: {val_generator.samples}")
        print(f"🎯 Classes: {list(train_generator.class_indices.keys())}")
        
        return train_generator, val_generator
    
    def create_fast_model(self):
        """Crear modelo optimizado y más pequeño"""
        model = tf.keras.Sequential([
            # Bloque 1
            tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(self.img_height, self.img_width, 3)),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.BatchNormalization(),
            
            # Bloque 2
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.BatchNormalization(),
            
            # Bloque 3
            tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D(2, 2),
            tf.keras.layers.BatchNormalization(),
            
            # Clasificación - MUCHO más pequeño
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(5, activation='softmax')
        ])
        
        # Compilar con optimizador mejorado
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_fast(self, epochs=10):
        """Entrenamiento rápido y eficiente"""
        print("🚀 FAST FLOWER CLASSIFIER TRAINING")
        print("="*50)
        
        try:
            # Cargar datos
            train_gen, val_gen = self.load_data_fast()
            
            # Crear modelo
            self.model = self.create_fast_model()
            
            print("📋 Model Summary (Optimized):")
            self.model.summary()
            
            # Callbacks para mejor entrenamiento
            callbacks = [
                tf.keras.callbacks.EarlyStopping(
                    patience=3, 
                    restore_best_weights=True,
                    monitor='val_accuracy'
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    factor=0.5, 
                    patience=2,
                    min_lr=1e-6
                )
            ]
            
            # Entrenar
            print("🎯 Training optimized model...")
            self.history = self.model.fit(
                train_gen,
                epochs=epochs,
                validation_data=val_gen,
                callbacks=callbacks,
                verbose=1
            )
            
            # Evaluar
            val_loss, val_accuracy = self.model.evaluate(val_gen, verbose=0)
            print(f"🎉 FINAL VALIDATION ACCURACY: {val_accuracy:.2%}")
            
            # Guardar en formato .keras (más moderno)
            self.model.save('models/fast_flower_classifier.keras')
            
            # También guardar en .h5 para compatibilidad
            self.model.save('models/fast_flower_classifier.h5')
            
            # Guardar información de clases
            with open('models/class_names.txt', 'w') as f:
                for cls in self.class_names:
                    f.write(f"{cls}\n")
            
            print("💾 Fast model saved in both .keras and .h5 formats")
            return self.history
            
        except Exception as e:
            print(f"❌ Training failed: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def plot_results(self):
        """Mostrar resultados"""
        if self.history is None:
            return
        
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(self.history.history['accuracy'], label='Training', linewidth=2)
        plt.plot(self.history.history['val_accuracy'], label='Validation', linewidth=2)
        plt.title('Model Accuracy', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.plot(self.history.history['loss'], label='Training', linewidth=2)
        plt.plot(self.history.history['val_loss'], label='Validation', linewidth=2)
        plt.title('Model Loss', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('fast_training.png', dpi=300, bbox_inches='tight')
        plt.show()

def main():
    os.makedirs('models', exist_ok=True)
    
    print("🌷 FAST FLOWER CLASSIFIER")
    print("="*50)
    
    classifier = FastFlowerClassifier()
    history = classifier.train_fast(epochs=10)
    
    if history is not None:
        classifier.plot_results()
        print("✅ FAST TRAINING COMPLETED!")
        print("🌐 Run: python app_english.py to test")
    else:
        print("❌ TRAINING FAILED!")

if __name__ == "__main__":
    main()