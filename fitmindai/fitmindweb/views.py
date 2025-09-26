# fitmindweb/views.py

from django.shortcuts import render, redirect
from django.urls import reverse
import pandas as pd
import joblib
import os
import google.generativeai as genai
import os
from django.http import JsonResponse
import json
from django.views.decorators.csrf import csrf_exempt

def landing(request):
    """Renders the new landing page."""
    return render(request, 'fitmindweb/landing.html')

def details(request):
    """Handles both displaying the details form and processing it."""
    if request.method == 'POST':
        # --- All your existing ML logic goes here ---
        age = int(request.POST.get('age'))
        height = int(request.POST.get('height'))
        weight = int(request.POST.get('weight'))
        gender = request.POST.get('gender')
        activity_level_str = request.POST.get('activity_level')

        if gender == 'Male':
            bmr = 88.362 + (13.397 * weight) + (4.799 * height) - (5.677 * age)
        else: # Female or Other
            bmr = 447.593 + (9.247 * weight) + (3.098 * height) - (4.330 * age)
        
        activity_multipliers = {
            'Sedentary': 1.2, 'Lightly Active': 1.375, 'Moderately Active': 1.55,
            'Very Active': 1.725, 'Extra Active': 1.9
        }
        multiplier = activity_multipliers.get(activity_level_str, 1.55)
        daily_calorie_needs = round(bmr * multiplier)

        gender_map = {'Female': 0, 'Male': 1, 'Other': 2}
        activity_map = {
            'Sedentary': 0, 'Lightly Active': 1, 'Moderately Active': 2,
            'Very Active': 3, 'Extra Active': 4
        }
        gender_encoded = gender_map.get(gender)
        activity_level_encoded = activity_map.get(activity_level_str)

        user_data_for_model = pd.DataFrame({
            'Age': [age], 'Height(cm)': [height], 'Weight(kg)': [weight],
            'Gender': [gender_encoded], 'Daily_Calorie_Needs': [daily_calorie_needs],
            'Activity_Level': [activity_level_encoded]
        })
        
        model_path = os.path.join(os.path.dirname(__file__), 'ml_model', 'fitmind_xgb_model.pkl')
        model = joblib.load(model_path)
        prediction_encoded = model.predict(user_data_for_model)[0]

        bmi = round(weight / ((height / 100) ** 2), 1)
        category_map = {
            3: 'Underweight', 0: 'Normal Weight', 2: 'Overweight', 1: 'Obese'
        }
        health_category = category_map.get(prediction_encoded, 'Unknown')
        recommendations = {
            'Underweight': {'fitness': "Focus on strength training...", 'diet': "Adopt a high-protein, calorie-surplus diet..."},
            'Normal Weight': {'fitness': "Maintain a balanced routine...", 'diet': "Continue with a balanced diet..."},
            'Overweight': {'fitness': "Prioritize cardiovascular exercises...", 'diet': "Follow a calorie-deficit plan..."},
            'Obese': {'fitness': "Start with low-impact cardio...", 'diet': "A strict calorie deficit is recommended..."}
        }
        result = recommendations.get(health_category, {})

        context = {
            'health_category': health_category,
            'fitness_rec': result.get('fitness'),
            'diet_rec': result.get('diet'),
            'bmi': bmi
        }
        # Instead of redirecting, we render the result page directly with the context
        return render(request, 'fitmindweb/result.html', context)

    # If it's a GET request, just show the details form
    return render(request, 'fitmindweb/details.html')

