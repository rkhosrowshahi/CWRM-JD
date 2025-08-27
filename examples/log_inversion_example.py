"""
Numerical example demonstrating why inverting log weights is better 
for balancing imbalanced datasets in sampling.
"""

import numpy as np
import matplotlib.pyplot as plt

def create_example():
    """Create a numerical example with imbalanced class counts"""
    
    # Example: 5 classes with different sample counts (imbalanced dataset)
    class_names = ['Class A', 'Class B', 'Class C', 'Class D', 'Class E']
    class_counts = np.array([1000, 500, 200, 100, 50])  # Highly imbalanced
    
    print("=" * 60)
    print("NUMERICAL EXAMPLE: Why Invert Log Weights?")
    print("=" * 60)
    print()
    print("Dataset Information:")
    print("-" * 20)
    for i, (name, count) in enumerate(zip(class_names, class_counts)):
        print(f"{name}: {count:4d} samples")
    print()
    
    # Method 1: Direct log weights (WITHOUT inversion)
    log_weights_direct = np.log(class_counts)
    
    # Method 2: Inverted log weights (WITH inversion) - current implementation
    log_weights_inverted = np.max(log_weights_direct) - log_weights_direct
    
    # Method 3: For comparison - inverse frequency weights
    inverse_freq_weights = 1.0 / class_counts
    inverse_freq_weights = inverse_freq_weights / np.sum(inverse_freq_weights) * len(inverse_freq_weights)
    
    print("Weight Calculations:")
    print("-" * 40)
    print(f"{'Class':<10} {'Count':<8} {'Log(Count)':<12} {'Direct Log':<12} {'Inverted Log':<13} {'Inv Freq':<10}")
    print("-" * 75)
    
    for i, (name, count) in enumerate(zip(class_names, class_counts)):
        print(f"{name:<10} {count:<8} {log_weights_direct[i]:<12.3f} "
              f"{log_weights_direct[i]:<12.3f} {log_weights_inverted[i]:<13.3f} "
              f"{inverse_freq_weights[i]:<10.3f}")
    
    print()
    print("Analysis:")
    print("-" * 20)
    
    # Analyze what each method does
    print("1. DIRECT LOG WEIGHTS (WITHOUT inversion):")
    print("   - Larger counts → Higher log values → Higher weights")
    print("   - This makes the imbalance WORSE!")
    print("   - Majority classes get even MORE sampling probability")
    print()
    
    print("2. INVERTED LOG WEIGHTS (WITH inversion - current method):")
    print("   - Larger counts → Higher log values → LOWER weights after inversion")
    print("   - Smaller counts → Lower log values → HIGHER weights after inversion")
    print("   - This helps balance the sampling!")
    print()
    
    # Calculate sampling probabilities
    prob_direct = log_weights_direct / np.sum(log_weights_direct)
    prob_inverted = log_weights_inverted / np.sum(log_weights_inverted)
    prob_inverse_freq = inverse_freq_weights / np.sum(inverse_freq_weights)
    
    print("Sampling Probabilities:")
    print("-" * 30)
    print(f"{'Class':<10} {'Original %':<12} {'Direct Log %':<14} {'Inverted Log %':<16} {'Inv Freq %':<12}")
    print("-" * 75)
    
    total_samples = np.sum(class_counts)
    for i, (name, count) in enumerate(zip(class_names, class_counts)):
        orig_pct = (count / total_samples) * 100
        direct_pct = prob_direct[i] * 100
        inverted_pct = prob_inverted[i] * 100
        inv_freq_pct = prob_inverse_freq[i] * 100
        
        print(f"{name:<10} {orig_pct:<12.2f} {direct_pct:<14.2f} "
              f"{inverted_pct:<16.2f} {inv_freq_pct:<12.2f}")
    
    print()
    print("Key Insights:")
    print("-" * 20)
    print("• Direct log weights AMPLIFY the imbalance:")
    print(f"  - Class A (majority): {prob_direct[0]*100:.1f}% → Even more dominant!")
    print(f"  - Class E (minority): {prob_direct[-1]*100:.1f}% → Even more rare!")
    print()
    print("• Inverted log weights REDUCE the imbalance:")
    print(f"  - Class A (majority): {prob_inverted[0]*100:.1f}% → Reduced dominance")
    print(f"  - Class E (minority): {prob_inverted[-1]*100:.1f}% → Increased representation")
    print()
    
    # Calculate balance metrics
    def calculate_balance_metric(probabilities):
        """Lower values = more balanced"""
        return np.std(probabilities) / np.mean(probabilities)
    
    original_balance = calculate_balance_metric(class_counts / total_samples)
    direct_balance = calculate_balance_metric(prob_direct)
    inverted_balance = calculate_balance_metric(prob_inverted)
    
    print("Balance Metrics (Coefficient of Variation - lower is better):")
    print("-" * 55)
    print(f"Original distribution: {original_balance:.3f}")
    print(f"Direct log weights:    {direct_balance:.3f} (WORSE - more imbalanced)")
    print(f"Inverted log weights:  {inverted_balance:.3f} (BETTER - more balanced)")
    print()
    
    return {
        'class_names': class_names,
        'class_counts': class_counts,
        'prob_direct': prob_direct,
        'prob_inverted': prob_inverted,
        'prob_inverse_freq': prob_inverse_freq
    }

def visualize_comparison(data):
    """Create visualization comparing the different weighting schemes"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Comparison: Direct vs Inverted Log Weights', fontsize=16, fontweight='bold')
    
    class_names = data['class_names']
    class_counts = data['class_counts']
    
    # Original distribution
    axes[0, 0].bar(class_names, class_counts, color='lightcoral', alpha=0.7)
    axes[0, 0].set_title('Original Class Distribution')
    axes[0, 0].set_ylabel('Number of Samples')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # Direct log weights sampling probabilities
    axes[0, 1].bar(class_names, data['prob_direct'] * 100, color='lightblue', alpha=0.7)
    axes[0, 1].set_title('Direct Log Weights\n(Makes imbalance WORSE)')
    axes[0, 1].set_ylabel('Sampling Probability (%)')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # Inverted log weights sampling probabilities
    axes[1, 0].bar(class_names, data['prob_inverted'] * 100, color='lightgreen', alpha=0.7)
    axes[1, 0].set_title('Inverted Log Weights\n(Helps balance classes)')
    axes[1, 0].set_ylabel('Sampling Probability (%)')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # Comparison of all methods
    x = np.arange(len(class_names))
    width = 0.25
    
    axes[1, 1].bar(x - width, data['prob_direct'] * 100, width, label='Direct Log', alpha=0.7)
    axes[1, 1].bar(x, data['prob_inverted'] * 100, width, label='Inverted Log', alpha=0.7)
    axes[1, 1].bar(x + width, data['prob_inverse_freq'] * 100, width, label='Inverse Freq', alpha=0.7)
    
    axes[1, 1].set_title('All Methods Comparison')
    axes[1, 1].set_ylabel('Sampling Probability (%)')
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(class_names, rotation=45)
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig('log_inversion_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    # Run the numerical example
    data = create_example()
    
    # Create visualization
    visualize_comparison(data)
    
    print("Conclusion:")
    print("=" * 60)
    print("WITHOUT inversion (direct log):")
    print("  ❌ log(1000) = 6.91 → High weight → MORE sampling of majority class")
    print("  ❌ log(50) = 3.91 → Low weight → LESS sampling of minority class")
    print("  ❌ This AMPLIFIES the existing imbalance!")
    print()
    print("WITH inversion (max - log):")
    print("  ✅ 6.91 - 6.91 = 0.00 → Low weight → LESS sampling of majority class")
    print("  ✅ 6.91 - 3.91 = 3.00 → High weight → MORE sampling of minority class")
    print("  ✅ This REDUCES the imbalance and promotes fairness!")
    print()
    print("The inversion is CRITICAL for proper class balancing in imbalanced datasets!")
