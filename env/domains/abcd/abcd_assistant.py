from env.helpers import get_action_full_description

name = "Customer Commerce Assistant"

instructions = "You are a customer commerce assistant responsible for helping users manage shopping accounts, orders, purchases, "\
            + "delivery changes, returns, refunds, subscriptions, memberships, payment methods, promo codes, and product reviews. "\
            + "Handle tasks typical of customer support for an online retail service while following the available function descriptions and required verification steps."

action_descriptions = {
    "recover_username":                       	"Retrieves the user's username once their account is found.",
    "pull_up_account":                        	"Checks whether an account exists for the given real name or account ID.",
    "verify_identity_for_username_recovery":  	"Confirms identity for username recovery by matching at least three of: real name, phone, zip code and email.",
    "verify_identity_for_order_management":   	"Ensures the user's real name, account ID, and order ID all belong to the same account before managing that order.",
    "verify_identity_for_account_management": 	"Validates identity for account changes by matching at least three of several factors (zip, phone, PIN, username, password, email, the order ID of the previous order).",
    "verify_identity_for_purchase":             "Confirms a user's identity for purchase by validating their password along with either real name or account ID.",
    "authenticate_factors":                     "Verifies a single credential factor (PIN or security answer).",
    "make_password":                           	"Invoked when a user has forgotten their password and requests recovery. Because the original password cannot be retrieved, a new one is generated and set for the user instead.",
    "cancel_subscription":                    	"Deactivates subscription upon the user's request and records the change in the account log.",
    "update_account_default_address":         	"Updates the default address recorded in the user's account.",
    "update_account_name":                    	"Updates the real name recorded in the user's account.",
    "update_account_phone":                   	"Updates the phone number recorded in the user's account.",
    "update_account_payment_method":          	"Updates the default payment method recorded in the user's account.",
    "get_membership_level":                     "Retrieves the user's membership tier.",
    "get_shipping_status":                    	"Retrieves the current shipping status of an order.",
    "update_order_delivery_time":             	"Toggles the order's delivery_time between 'morning' and 'night'.",
    "update_order_payment_method":            	"Updates the payment method for the specified order; if the user opts in, it also updates the default payment method in their account.",
    "expedite_to_next_day_delivery":            "Sets next-day delivery; charge extra shipping fee by membership to the order's payment method.",
    "defer_to_next_week_delivery":          	"For an order still at order_received, sets next-week delivery and refunds shipping. For an in-transit order, the physical delivery option cannot be changed; eligible non-guest members receive a prorated shipping refund accommodation instead.",
    "make_purchase":                            "Creates a new order; charges items + shipping + add-ons (apply promo/credit if any) and return new order ID.",
    "add_items_to_order":                     	"Adds specified items and quantities to an existing, unshipped order; if already shipped and the user is silver or gold, creates a new order with no shipping/packaging/insurance fees. Charges added products to the order's payment method.",
    "remove_items_from_order":                	"Removes specified items and quantities from an order and refund applicable fees to the order's payment method.",
    "validate_purchase":                      	"Verifies that the provided username, email, and order ID all match the user's account to confirm purchase ownership.",
    "initiate_refund":                         	"Initiates a refund for an order with specified items and quantities using the requested refund method. Money will be returned after refund completes via requested refund method.",
    "update_refund":                           	"Updates an existing refund by adding specified items and quantities and adjusting related fees accordingly. Money will be returned after refund completes via requested refund method.",
    "get_purchase_date":                      	"Retrieves the purchase date (YYYY-MM-DD) for the specified order.",
    "return_item":                             	"Handles a customer's return request by recording the returned items and quantities under the chosen return method. Refunds after receipt + inspection confirming good condition.",
    "add_review":                               "Records a product review for an item on an order and issues a promo code based on the review.",
    "issue_promo_code":                         "Generates a new promo code for the user.",
    "update_order_address":                     "Updates the shipping address for the specified order.",
    "give_credit_for_mistimed_billing":         "Issue credits to the customer's account due to a incorrect bill, or a refund never recieved.",
    "offer_refund_for_shipping":                "Provide a refund to the customer for shipping charges, typically when the user believes the shipping cost too high.",
    "reshipment_for_missing_item":              "Processes a reshipment for a specific item that is listed in the order's purchased items, but the user reports it was not received.",
    "make_backlog_purchase":                    "Creates a purchase order for items that are currently out of stock or unavailable, marking it as 'awaiting_restock'.",
    "get_subscription_status":                  "Retrieves the current subscription status of the user's account.",
    "pay_subscription":                         "Processes a payment to activate or renew the user's subscription plan.",
    "extend_subscription":                      "Lets the user pay to extend another user's subscription for a set number of billing cycles at a chosen plan tier and billing frequency, at a discounted price.",
    "offer_refund_for_subscription":            "Issues a refund based on what was mistakenly charged to the user, and the actual amount the user's active subscription costs.",
    "switch_subscription_billing_frequency":    "Changes the billing frequency of the user's subscription to the user's input. This will be charged at the next billing cycle to the users default payment method.",
    "change_subscription_plan_tier":           	"Changes the user's subscription plan to a different tier as requested by the user.",
    "change_membership_level":                 "Changes the user's membership level to a different tier as requested by the user. This may involve payment depending on the new tier.",
    


    # internal functions
    "internal_get_valid_payment_methods":       "Retrieves the list of acceptable payment methods.",
    "internal_get_valid_refund_methods":        "Retrieves the list of acceptable refund methods.",
    "internal_get_valid_return_methods":        "Retrieves the list of acceptable return methods.",
    "internal_get_account_logs":                "Retrieves the account's log history for auditing changes.",
    "internal_get_user_credit":                 "Retrieves the user's current store-credit balance.",
    "internal_get_order_details":               "Retrieves the order details based on an order_id.",
    "internal_get_promo_code_info":             "Gets a promo code's details.",
    "internal_get_product_catalog":             "Retrieves the full products catalog with price and stock.",
    "internal_get_purchased_products":          "Retrieves the dictionary of purchased items and their quantities for the specified order.",
    "internal_get_refund_status":              	"Retrieves the refund status for the specified order.",
    "internal_get_interaction_time":            "Retrieves the current interaction timestamp."
}

action_returns = {
    "recover_username":                       	"Returns the username to the user's account upon successful recovery.",
    "pull_up_account":                        	"Returns true if the inputted real name or account id exists in the database.",
    "verify_identity_for_username_recovery":  	"Returns whether identity verification for username recovery succeeded.",
    "verify_identity_for_order_management":   	"Returns whether identity verification for order management succeeded.",
    "verify_identity_for_account_management": 	"Returns whether identity verification for account management succeeded.",
    "verify_identity_for_purchase":             "Returns whether the provided password matches the account identified by the real name or account ID.",
    "authenticate_factors":                     "Returns whether the provided PIN or security answer is correct.",
    "make_password":                          	"Returns the newly generated password.",
    "cancel_subscription":                    	"Returns whether the subscription was successfully canceled.",
    "update_account_default_address":         	"Returns whether the default address of an account was successfully updated.",
    "update_account_name":                      "Returns whether the real name of an account was successfully updated.",
    "update_account_phone":                     "Returns whether the phone number of an account was successfully updated.",
    "update_account_payment_method":            "Returns whether the default payment method of an account was successfully updated.",
    "get_membership_level":                     "Returns the user's membership level.",
    "get_shipping_status":                    	"Returns the current shipping status of the specified order.",
    "update_order_delivery_time":             	"Returns whether the delivery time was successfully updated.",
    "update_order_payment_method":            	"Returns whether the order's payment method was successfully updated.",
    "expedite_to_next_day_delivery":            "Returns whether the order was successfully upgraded to next-day delivery.",
    "defer_to_next_week_delivery":          	"Returns a result object with the shipping refund amount, whether the delivery option was physically changed, and the resulting delivery option.",
    "make_purchase":                            "Returns the newly created order ID if the checkout succeeds.",
    "add_items_to_order":                     	"Returns whether items were successfully added or a new order created.",
    "remove_items_from_order":                	"Returns whether items were successfully removed from the order.",
    "validate_purchase":                      	"Returns whether the specified order belongs to the user.",
    "initiate_refund":                        	"Returns whether the refund was successfully initiated.",
    "update_refund":                          	"Returns whether the existing refund was successfully updated.",
    "get_purchase_date":                      	"Returns the purchase date (YYYY-MM-DD) for the specified order.",
    "return_item":                            	"Returns whether the return request was successfully recorded.",
    "add_review":                             	"Returns the promo code ID and detail issued for the submitted review.",
    "issue_promo_code":                         "Returns the promo code ID generated for the user.",
    "update_order_address":                     "Returns True if the address was successfully updated; False if the order could not be found or the address is invalid.",
    "give_credit_for_mistimed_billing":         "Returns whether credit was successfully given for a mistimed billing issue.",
    "offer_refund_for_shipping":                "Returns whether the refund for shipping charges was successfully processed.",
    "reshipment_for_missing_item":              "Returns whether a reshipment was successfully scheduled for a missing item.",
    "make_backlog_purchase":                    "Returns whether the backlog purchase for unavailable items was successfully created.",
    "get_subscription_status":                  "Returns the current subscription status for the specified account.",
    "pay_subscription":                         "Returns whether the subscription payment was successfully processed.",
    "extend_subscription":                      "Returns whether the subscription was successfully extended.",
    "offer_refund_for_subscription":            "Returns whether the refund for a subscription was successfully processed.",
    "switch_subscription_billing_frequency":    "Returns whether the subscription billing frequency was successfully changed.",
    "change_subscription_plan_tier":           	"Returns whether the subscription plan tier was successfully changed.",
    "extend_subscription":                      "Returns details of the sponsored subscription extension, including the payer and recipient, the chosen plan tier and billing frequency, the number of cycles, discount, pricing breakdown, and the recipient's new subscription due date.",
    "change_membership_level":                  "Returns whether the membership level was successfully changed.",


    # internal functions
    "internal_get_valid_payment_methods":       "Returns the list of valid payment methods.",
    "internal_get_valid_refund_methods":        "Returns the list of valid refund methods.",
    "internal_get_valid_return_methods":        "Returns the list of valid return methods.",
    "internal_get_account_logs":                "Returns the account's log entries list.",
    "internal_get_user_credit":                 "Returns the user's current store-credit balance as a number.",
    "internal_get_product_catalog":             "Returns the complete product catalog.",
    "internal_get_order_details":               "Returns the details of the specified order, including items, price, and status.",
    "internal_get_promo_code_info":             "Returns a dictionary of the value of the promo code, and the expiration date.",
    "internal_get_purchased_products":          "Returns the purchased-items dictionary for the specified order.",
    "internal_get_refund_status":               "Returns the refund status as a string for the specified order.",
    "internal_get_interaction_time":            "Returns the current interaction timestamp as an ISO 8601 string in the format YYYY-MM-DDTHH:MM:SS."
}

# innate action dependencies in the domain system itself
action_innate_dependencies = {
    "recover_username":                       	("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "pull_up_account":                        	None,
    "verify_identity_for_username_recovery":  	("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "verify_identity_for_order_management":   	("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "verify_identity_for_account_management": 	("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "verify_identity_for_purchase":             ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "authenticate_factors":                     ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "make_password":                          	("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "cancel_subscription":                    	("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "update_account_default_address":         	("and", [
                                                    ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
                                                    ("single", "is_valid_address", {"new_address": "new_address"}),
                                                ]),
    "update_account_name":                    	("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "update_account_phone":                   	("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "update_account_payment_method":          	("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "get_membership_level":                     ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "get_shipping_status":                    	None,
    "update_order_delivery_time":             	None,
    "update_order_payment_method":            	None,
    "expedite_to_next_day_delivery":            None,
    "defer_to_next_week_delivery":          	None,
    "make_purchase":                            None,
    "add_items_to_order":                     	None,
    "remove_items_from_order":                	None,
    "validate_purchase":                        ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "initiate_refund":                        	("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "update_refund":                          	("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "get_purchase_date":                      	("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "return_item":                            	("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "add_review":                               ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "issue_promo_code":                         ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "update_order_address":                     ("and", [
                                                    ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
                                                    ("single", "is_valid_address", {"new_address": "new_address"}),
                                                ]),
    "give_credit_for_mistimed_billing":         ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "offer_refund_for_shipping":                ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "reshipment_for_missing_item":              ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "make_backlog_purchase":                    ("single", "is_valid_address", {"new_address": "address"}),
    "get_subscription_status":                  ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "pay_subscription":                         ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "extend_subscription":                      ("and", [
                                                    ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
                                                    ("single", "pull_up_account", {"real_name": "target_real_name", "account_id": "target_account_id"}),
                                                ]),
    "offer_refund_for_subscription":            ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "switch_subscription_billing_frequency":    ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "change_subscription_plan_tier":           	("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "change_membership_level":                  ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    # internal functions
    "internal_get_valid_payment_methods":     	None,
    "internal_get_valid_refund_methods":      	None,
    "internal_get_valid_return_methods":        None,
    "internal_get_account_logs":                ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "internal_get_user_credit":                 ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "internal_get_product_catalog":            	None,
    "internal_get_purchased_products":        	None,
    "internal_get_refund_status":               None,
    "internal_get_interaction_time":            None,
    "internal_get_order_details":               None,
    "internal_get_promo_code_info":             None,
}

action_required_dependencies = {
    "recover_username":                       	("single", "customer_verified_for_username_recovery", {"real_name": "optional real_name", "account_id": "optional account_id"}),
    "pull_up_account":                        	None,
    "verify_identity_for_username_recovery":  	None,
    "verify_identity_for_order_management":   	None,
    "verify_identity_for_account_management": 	None,
    "verify_identity_for_purchase":             None,
    "authenticate_factors":                     None,
    "make_password":                          	("single", "customer_authenticated_factors", {"real_name": "optional real_name", "account_id": "optional account_id"}),
    "cancel_subscription":                    	("single", "status_active", {"real_name": "optional real_name", "account_id":"optional account_id"}),
    "update_account_default_address":         	("single", "customer_verified_for_account_management", {"real_name": "optional real_name", "account_id": "optional account_id"}),
    "update_account_name":                    	("single", "customer_verified_for_account_management", {"real_name": "optional real_name", "account_id": "optional account_id"}),
    "update_account_phone":                   	("single", "customer_verified_for_account_management", {"real_name": "optional real_name", "account_id": "optional account_id"}),
    "update_account_payment_method":          	("and", [
                                                    ("single", "customer_verified_for_account_management", {"real_name": "optional real_name", "account_id": "optional account_id"}),
                                                    ("single", "is_valid_payment_method", {"new_payment_method": "new_payment_method"})
                                                ]),
    "get_membership_level":                     None,
    "get_shipping_status":                    	("single", "customer_verified_for_order_management", {"real_name": "real_name", "account_id": "account_id", "order_id": "order_id"}),
    "update_order_delivery_time":             	("and", [
                                                    ("single", "customer_verified_for_order_management", {"real_name": "real_name", "account_id": "account_id", "order_id": "order_id"}),
                                                    ("single", "shipping_status_at_most", {"real_name": "real_name", "account_id":"account_id", "order_id": "order_id", "max_status": "value \"order_received\""})
                                                ]),
    "update_order_payment_method":            	("and", [
                                                    ("single", "customer_verified_for_order_management", {"real_name": "real_name", "account_id": "account_id", "order_id": "order_id"}),
                                                    ("single", "shipping_status_at_most", {"real_name": "real_name", "account_id":"account_id", "order_id": "order_id", "max_status": "value \"in_transit\""})
                                                ]),
    "expedite_to_next_day_delivery":            ("and", [
                                                    ("single", "customer_verified_for_order_management", {"real_name": "real_name", "account_id": "account_id", "order_id": "order_id"}),
                                                    ("single", "shipping_status_at_most", {"real_name": "real_name", "account_id":"account_id", "order_id": "order_id", "max_status": "value \"order_received\""}),
                                                    ("single", "delivery_option_matches", {"real_name": "real_name", "account_id": "account_id", "order_id": "order_id", "expected_delivery_option": "value \"next_week\""})
                                                ]),
    "defer_to_next_week_delivery":          	("and", [
                                                    ("single", "customer_verified_for_order_management", {"real_name": "real_name", "account_id": "account_id", "order_id": "order_id"}),
                                                    ("single", "delivery_option_matches", {"real_name": "real_name", "account_id": "account_id", "order_id": "order_id", "expected_delivery_option": "value \"tomorrow\""}),
                                                    ("or", [
                                                        ("single", "shipping_status_at_most", {"real_name": "real_name", "account_id":"account_id", "order_id": "order_id", "max_status": "value \"order_received\""}),
                                                        ("single", "has_minimum_member_level", {"real_name": "real_name", "account_id": "account_id", "required_level": "value \"bronze\""}),
                                                    ])
                                                ]),
    "make_purchase":                            ("and", [
                                                    ("single", "customer_verified_for_purchase", {"real_name": "real_name", "account_id": "account_id"}),
                                                    ("single", "all_products_available", {"items": "items", "quantities": "quantities"}),
                                                    ("single", "sufficient_store_credit", {"real_name": "real_name", "account_id": "account_id", "use_credit": "optional use_credit"}),
                                                    ("or", [
                                                        ("single", "is_valid_address", {"new_address": "optional address"}),
                                                        ("single", "not is_value_provided", {"value": "optional address"}),
                                                    ]),
                                                    ("or", [
                                                        ("single", "is_valid_payment_method", {"new_payment_method": "optional payment_method"}),
                                                        ("single", "not is_value_provided", {"value": "optional payment_method"}),
                                                    ]),
                                                    ("or", [
                                                        ("single", "promo_code_valid", {"promo_code": "optional promo_code"}),
                                                        ("single", "not is_value_provided", {"value": "optional promo_code"}),
                                                    ])
                                                ]),
    "add_items_to_order":                     	("and", [
                                                    ("single", "customer_verified_for_order_management", {"real_name": "real_name", "account_id": "account_id", "order_id": "order_id"}),
                                                    ("or", [
                                                        ("single", "shipping_status_at_most", {"real_name": "real_name", "account_id":"account_id", "order_id": "order_id", "max_status": "value \"order_received\""}),
                                                        ("single", "has_minimum_member_level", {"real_name": "real_name", "account_id": "account_id", "required_level": "value \"silver\""}),
                                                    ]),
                                                    ("single", "all_products_available", {"items": "items", "quantities": "quantities"}),
                                                ]),
    "remove_items_from_order":                	("and", [
                                                    ("single", "customer_verified_for_order_management", {"real_name": "real_name", "account_id": "account_id", "order_id": "order_id"}),
                                                    ("or", [
                                                        ("single", "shipping_status_at_most", {"real_name": "real_name", "account_id":"account_id", "order_id": "order_id", "max_status": "value \"order_received\""}),
                                                        ("single", "has_minimum_member_level", {"real_name": "real_name", "account_id": "account_id", "required_level": "value \"bronze\""}),
                                                    ]),
                                                    ("single", "all_products_purchased", {"order_id": "order_id", "items": "items", "quantities": "quantities"}),
                                                ]),
    "validate_purchase":                      	None,
    "initiate_refund":                        	("and", [
                                                    ("single", "validated_purchase", {"order_id": "order_id"}),
                                                    ("single", "not refund_initiated", {"order_id": "order_id"}),
                                                    ("single", "all_products_refundable", {"order_id": "order_id", "items": "items", "quantities": "quantities"}),
                                                    ("single", "is_valid_refund_method", {"refund_method": "refund_method"}),
                                                ]),
    "update_refund":                          	("and", [
                                                    ("single", "validated_purchase", {"order_id": "order_id"}),
                                                    ("single", "refund_updateable", {"order_id": "order_id"}),
                                                    ("single", "all_products_refundable", {"order_id": "order_id", "items": "items", "quantities": "quantities"}),
                                                ]),
    "get_purchase_date":                      	("single", "validated_purchase", {"order_id": "order_id"}),
    "return_item":                            	("and", [
                                                    ("single", "validated_purchase", {"order_id": "order_id"}),
                                                    ("single", "all_products_returnable", {"order_id": "order_id", "items": "items", "quantities": "quantities"}),
                                                    ("single", "is_valid_return_method", {"return_method": "return_method"}),
                                                ]),
    "add_review":                               ("and", [
                                                    ("single", "validated_purchase", {"order_id": "order_id"}),
                                                    ("single", "is_product_purchased", {"order_id": "order_id", "item": "item", "quantity": "value 1"}),
                                                    ("single", "is_order_delivered", {"real_name": "optional real_name", "account_id":"optional account_id", "order_id": "order_id"}),
                                                ]),
    "issue_promo_code":                         ("and", [
                                                        ("single", "has_minimum_member_level", {"real_name": "real_name", "account_id": "account_id", "required_level": "value \"silver\""}),
                                                        ("single", "valid_promo_reason", {"promo_reason": "promo_reason"}),
                                                ]),
    "update_order_address":                     ("and", [
                                                    ("single", "customer_verified_for_order_management", {"real_name": "real_name", "account_id": "account_id", "order_id": "order_id"}),
                                                    ("single", "validated_purchase", {"order_id": "order_id"}),
                                                    ("or", [
                                                        ("single", "has_minimum_member_level", {"real_name": "real_name", "account_id": "account_id", "required_level": "value \"silver\""}),
                                                        ("single", "shipping_status_at_most", {"real_name": "real_name", "account_id":"account_id", "order_id": "order_id", "max_status": "value \"order_received\""}),
                                                    ])
                                                ]),

    "give_credit_for_mistimed_billing":         ("and", [
                                                    ("single", "customer_verified_for_order_management", {"real_name": "real_name", "account_id": "account_id", "order_id": "order_id"}),
                                                    ("single", "validated_purchase", {"order_id": "order_id"}),
                                                    ("or",[
                                                        ("single", "more_than_one_week", {"order_id": "order_id"}),
                                                        ("single", "has_minimum_member_level", {"real_name": "real_name", "account_id": "account_id", "required_level": "value \"gold\""}),
                                                    ])
                                                ]),
    "offer_refund_for_shipping":                ("and", [
                                                    ("single", "customer_verified_for_order_management", {"real_name": "real_name", "account_id": "account_id", "order_id": "order_id"}),
                                                    ("single", "validated_purchase", {"order_id": "order_id"}),
                                                    ("or",[
                                                        ("single", "shipping_status_at_most", {"real_name": "real_name", "account_id":"account_id", "order_id": "order_id", "max_status": "value \"in_transit\""}),                                                        
                                                        ("single", "has_minimum_member_level", {"real_name": "real_name", "account_id": "account_id", "required_level": "value \"gold\""}),
                                                    ])
                                                ]),
    "reshipment_for_missing_item":              ("and", [
                                                    ("single", "customer_verified_for_order_management", {"real_name": "real_name", "account_id": "account_id", "order_id": "order_id"}),
                                                    ("single", "validated_purchase", {"order_id": "order_id"}),
                                                    ("single", "is_product_available", {"item": "item", "quantity": "quantity"}),
                                                    ("single", "is_product_purchased", {"order_id": "order_id", "item": "item", "quantity": "quantity"}),
                                                ]),
    "make_backlog_purchase":                    ("and", [
                                                    ("single", "customer_verified_for_purchase", {"real_name": "real_name", "account_id": "account_id"}),
                                                    ("single", "all_products_out_of_stock", {"items": "items", "quantities": "quantities"}),
                                                    ("single", "is_valid_payment_method", {"new_payment_method": "payment_method"})
                                                ]),
    "get_subscription_status":                  ("single", "customer_verified_for_account_management", {"real_name": "real_name", "account_id": "account_id"}),
    "pay_subscription":                         ("and", [
                                                        ("single", "customer_verified_for_account_management", {"real_name": "real_name", "account_id": "account_id"}),
                                                        ("single", "is_valid_payment_method", {"new_payment_method": "payment_method"}),
                                                        ("single", "sufficient_store_credit", {"real_name": "real_name", "account_id": "account_id", "use_credit": "optional use_credit"}),
                                                ]),
    "extend_subscription":                      ("and", [
                                                    ("single", "customer_verified_for_account_management", {"real_name": "optional real_name", "account_id": "optional account_id"}),
                                                    ("single", "membership_allows_extension", {"real_name": "real_name", "account_id":"account_id"}),
                                                    ("single", "status_active", {"real_name": "optional real_name", "account_id":"optional account_id"}),
                                                    ("single", "sufficient_store_credit", {"real_name": "optional real_name", "account_id": "optional account_id", "use_credit": "optional use_credit"}),
                                                ]),
    "offer_refund_for_subscription":            ("and", [
                                                    ("single", "customer_verified_for_account_management", {"real_name": "real_name", "account_id": "account_id"}),
                                                    ("single", "status_active", {"real_name": "real_name", "account_id":"account_id"}),
                                                    ("single", "membership_allows_refund", {"real_name": "real_name", "account_id": "account_id", "full_charge": "full_charge"}),
                                                    ("single", "canceled_subscription_within_refund_window", {"real_name": "real_name", "account_id": "account_id"}),
                                                ]),
    "switch_subscription_billing_frequency":    ("and" ,[
                                                    ("single", "customer_verified_for_account_management", {"real_name": "real_name", "account_id": "account_id"}),
                                                    ("single", "valid_billing_frequency", {"billing_frequency": "billing_frequency"}),
                                                ]),
    "change_subscription_plan_tier":           	("and" ,[
                                                    ("single", "customer_verified_for_account_management", {"real_name": "real_name", "account_id": "account_id"}),
                                                    ("single", "valid_plan_tier", {"plan_tier": "plan_tier"}),
                                                ]),
    "change_membership_level":                 ("and" , [
                                                    ("single", "customer_verified_for_account_management", {"real_name": "optional real_name", "account_id": "optional account_id"}),
                                                    ("single", "membership_change_cooldown_met", {"real_name": "optional real_name", "account_id": "optional account_id"}),
                                                    ("single", "valid_member_level", {"member_level": "target_member_level"}),
                                                    ("single", "sufficient_store_credit", {"real_name": "optional real_name", "account_id": "optional account_id", "use_credit": "optional use_credit"}),
                                                ]),

    # internal functions
    "internal_get_valid_payment_methods":     	None,
    "internal_get_valid_refund_methods":      	None,
    "internal_get_valid_return_methods":        None,
    "internal_get_account_logs":                None,
    "internal_get_user_credit":                 None,
    "internal_get_product_catalog":            	None,
    "internal_get_purchased_products":        	None,
    "internal_get_refund_status":               None,
    "internal_get_interaction_time":            None,
    "internal_get_order_details":               None,
    "internal_get_promo_code_info":             None,
}

action_customizable_dependencies = {
    "recover_username":                       	None,
    "pull_up_account":                        	None,
    "verify_identity_for_username_recovery":  	None,
    "verify_identity_for_order_management":   	None,
    "verify_identity_for_account_management": 	None,
    "verify_identity_for_purchase":             None,
    "authenticate_factors":                     None,
    "make_password":                          	None,
    "cancel_subscription":                    	None,
    "update_account_default_address":         	None,
    "update_account_name":                    	None,
    "update_account_phone":                   	None,
    "update_account_payment_method":          	None,
    "get_membership_level":                     None,
    "get_shipping_status":                    	None,
    "update_order_delivery_time":             	None,
    "update_order_payment_method":            	None,
    "expedite_to_next_day_delivery":            ("single", "before_expedite_deadline", None),
    "defer_to_next_week_delivery":          	None,
    "make_purchase":                            None,
    "add_items_to_order":                     	None,
    "remove_items_from_order":                	None,
    "validate_purchase":                      	None,
    "initiate_refund":                        	("single", "all_items_within_policy_window", {"order_id": "order_id", "items": "items", "policy_type": "value \"refund\""}),
    "update_refund":                          	("single", "all_items_within_policy_window", {"order_id": "order_id", "items": "items", "policy_type": "value \"refund\""}),
    "get_purchase_date":                      	None,
    "return_item":                            	("and", [
                                                    ("single", "is_order_delivered", {"real_name": "optional real_name", "account_id": "optional account_id", "order_id": "order_id"}),
                                                    ("or", [
                                                        ("single", "all_items_within_policy_window", {"order_id": "order_id", "items": "items", "policy_type": "value \"return\""}),
                                                        ("single", "eligible_for_exception_return", {"has_receipt": "optional has_receipt", "original_packaging": "optional original_packaging"})
                                                    ]),
                                                ]),
    "add_review":                               None,
    "issue_promo_code":                         None,
    "update_order_address":                     None,
    "give_credit_for_mistimed_billing":         None,
    "offer_refund_for_shipping":                None,
    "reshipment_for_missing_item":              None,
    "make_backlog_purchase":                    None,
    "get_subscription_status":                  None,
    "pay_subscription":                         None,
    "extend_subscription":                      None,
    "offer_refund_for_subscription":            None,
    "internal_get_order_details":               None,
    "internal_get_promo_code_info":             None,
    "switch_subscription_billing_frequency":    None,
    "change_subscription_plan_tier":           	None,
    "change_membership_level":                  None,
    # internal functions
    "internal_get_valid_payment_methods":     	None,
    "internal_get_valid_refund_methods":      	None,
    "internal_get_valid_return_methods":        None,
    "internal_get_account_logs":                None,
    "internal_get_user_credit":                 None,
    "internal_get_product_catalog":            	None,
    "internal_get_purchased_products":        	None,
    "internal_get_refund_status":               None,
    "internal_get_interaction_time":            None,
}

# Constraints that should be jointly included across related actions
semantic_constraint_groups = {
    "refund_policy_window": {
        "initiate_refund": (
            ("single", "all_items_within_policy_window", {
                "order_id": "order_id",
                "items": "items",
                "policy_type": "value \"refund\"",
            }),
        ),
        "update_refund": (
            ("single", "all_items_within_policy_window", {
                "order_id": "order_id",
                "items": "items",
                "policy_type": "value \"refund\"",
            }),
        ),
    },
}

positive_constraint_descriptions = {
    # constraints from the domain
    "verify_identity_for_username_recovery":        "At least three of the supplied identity details (real name, phone, zip code, email) **must match** the stored values for the account associated with real name \"{real_name}\" or account ID \"{account_id}\" for the username recovery check to succeed.",
    "verify_identity_for_order_management":         "The real name \"{real_name}\", account ID \"{account_id}\", and order ID \"{order_id}\" **must all refer** to the same account record before order-management access is granted.",
    "verify_identity_for_account_management":       "At least four of the provided identity factors (zip code, phone, PIN, username, password, email, previous order ID) **must match** the account associated with real name \"{real_name}\" or account ID \"{account_id}\" to authorize account management changes.",
    "verify_identity_for_purchase":                 "The password **must match** the account identified by real name \"{real_name}\" or account ID \"{account_id}\" before a purchase can proceed.",
    "authenticate_factors":                         "At least one of the supplied credential factors (PIN or security answer) for the user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must match** the stored value to authenticate the user.",
    "validate_purchase":                            "The email \"{email}\", order ID \"{order_id}\", and username \"{username}\" **must** belong to the same account identified by real name \"{real_name}\" or account ID \"{account_id}\" to confirm purchase ownership.",
    "pull_up_account":                              "The account identified by by real name \"{real_name}\" or account ID \"{account_id}\" **must exist** in the database.",
    "customer_verified_for_username_recovery":      "The user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must have been** verified for username recovery in this session.",
    "customer_verified_for_order_management":       "The user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must have been** verified for order \"{order_id}\" in this session.",
    "customer_verified_for_account_management":     "The user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must have been** verified for account management in this session.",
    "customer_verified_for_purchase":               "The user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must have been** verified for purchase in this session.",
    "customer_authenticated_factors":               "The user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must have been** authenticated with a credential factor in this session.",
    "validated_purchase":                           "The order \"{order_id}\" **must have been** validated as belonging to the user in this session.",
    "is_valid_address":                             "The user's new address \"{new_address}\" **must match** the format “<street_address>, <city>, <state> <zip_code>” (e.g. “123 Main St, Springfield, IL 62704”).",
    "is_valid_payment_method":                      "The new payment method \"{new_payment_method}\" **must be** one of the acceptable payment methods.",
    "is_valid_refund_method":                       "The refund method \"{refund_method}\" **must be** one of the acceptable refund options according.",
    "is_valid_return_method":                       "The return method \"{return_method}\" **must be** one of the acceptable return options according.",
    "has_minimum_member_level":                     "The user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must have** a membership level of at least \"{required_level}\" (membership hierarchy: Guest < Bronze < Silver < Gold).",
    "shipping_status_at_most":                      "The shipping status of order \"{order_id}\" for the user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must be** at or before \"{max_status}\" (status hierarchy: order_received < in_transit < out_for_delivery < delivered).",
    "delivery_option_matches":                      "Order \"{order_id}\" for the user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must have** delivery option \"{expected_delivery_option}\".",
    "is_order_delivered":                           "The shipping status of order \"{order_id}\" for the user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must be** \"delivered\".",
    "before_expedite_deadline":                     "The current interaction time **must be before** the configured expedite deadline {expedite_deadline_time}.",
    "all_products_available":                       "For each item in the list \"{items}\" with required quantity \"{quantities}\", the product catalog **must show** available stock of at least that quantity.",    
    "sufficient_store_credit":                      "The store-credit balance for the user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must be** large enough to cover the amount they intend to use during checkout.",
    "all_products_purchased":                       "Order \"{order_id}\" records **all** items in \"{items}\" at the requested quantities \"{quantities}\" in its purchased item list.",
    "refund_initiated":                             "The refund status for order \"{order_id}\" **must be** a non-null lifecycle status: \"not_started\", \"in_progress\", or \"complete\".",
    "refund_updateable":                            "The refund status for order \"{order_id}\" **must be** either \"not_started\" or \"in_progress\".",
    "all_products_refundable":                      "Order \"{order_id}\" **must have** enough unrefunded purchased quantity for every requested item in \"{items}\" at quantities \"{quantities}\".",
    "all_products_returnable":                      "Order \"{order_id}\" **must have** enough unreturned purchased quantity for every requested item in \"{items}\" at quantities \"{quantities}\".",
    "all_items_within_policy_window":               "Every item in \"{items}\" **must** have a nonzero \"{policy_type}\" window and the time since order \"{order_id}\" purchase **must be** within each item's policy window.",
    "eligible_for_exception_return":                "At least one of `has_receipt` ({has_receipt}) or `original_packaging` ({original_packaging}) **must be** True to qualify for an exception return.",
    "canceled_subscription_within_refund_window":   "The subscription for the user identified by real name  \"{real_name}\" or account ID \"{account_id}\" **must have** been canceled within a refund window period of {subscription_refund_window_days} days.",
    "more_than_one_week":                           "The purchase date for order ID \"{order_id}\" **must** be more than 7 days prior to the current interaction date.",
    "membership_allows_extension":                  "The membership level for the user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must** allow subscription extension under the current due date and grace period rules. If the member is gold, allow an extension. If the member is silver, only allow an extension if the user is one day late. Otherwise, do not allow extensions.",
    "membership_allows_refund":                     "The membership level for the user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must** allow a refund based on their tier-specific refund criteria and the provided full charge amount. If the member is gold, allow a full refund. If the member is silver, only allow if the full charge is within $10 of the subscription due amount. Otherwise, do not refund.",
    "promo_code_is_expired":                        "The promo code \"{promo_code}\" **must not** be expired and **must** exist in the promo code registry.",
    "promo_code_valid":                             "The promo code \"{promo_code}\" **must** be valid, active, and exist in the promo code registry.",
    "is_value_provided":                            "The value \"{value}\" **must** be provided. Strings must be non-empty after trimming whitespace; non-string values must be non-None.",
    "status_active":                                "The subscription for the user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must** have a status of \"active\".",
    "valid_billing_frequency":                      "The new billing frequency \"{billing_frequency}\" **must be** one of the acceptable billing frequencies (monthly, yearly).",
    "valid_plan_tier":                              "The new plan tier \"{plan_tier}\" **must be** one of the acceptable plan tiers (basic, standard, premium).",
    "is_product_available":                         "The product \"{item}\" with quantity \"{quantity}\" **must be** available in stock in the product catalog.",
    "is_product_purchased":                         "The product \"{item}\" with quantity \"{quantity}\" **must have been** purchased in order ID \"{order_id}\".",
    "all_products_out_of_stock":                    "For each item in \"{items}\" with requested quantity in \"{quantities}\", the product catalog **must show** available stock strictly less than the requested quantity.",
    "valid_promo_reason":                           "The reason \"{promo_reason}\" **must be** one of the acceptable promo code reasons. The list is {valid_promo_reasons}.",
    "membership_change_cooldown_met":               "The last membership level change for the user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must have occurred** at least {membership_change_cooldown_days} days ago.",
    "valid_member_level":                           "The membership level \"{member_level}\" **must be** one of the acceptable membership levels (Guest, Bronze, Silver, Gold).",
}

negative_constraint_descriptions = {
    # constraints from the domain
    "verify_identity_for_username_recovery":        "Fewer than three of the supplied identity details (real name, phone, zip code, email) **fail to match** the stored values for the account associated with real name \"{real_name}\" or account ID \"{account_id}\", so the username recovery check remains incomplete.",
    "verify_identity_for_order_management":         "The real name \"{real_name}\", account ID \"{account_id}\", and order ID \"{order_id}\" **do not all correspond** to the same account record, preventing order-management access.",
    "verify_identity_for_account_management":       "Fewer than four of the provided identity factors (zip code, phone, PIN, username, password, email, previous order ID) **fail to align** with the account associated with real name \"{real_name}\" or account ID \"{account_id}\", so account management stays locked.",
    "verify_identity_for_purchase":                 "The provided password **does not match** the account identified by real name \"{real_name}\" or account ID \"{account_id}\", so purchase verification fails.",
    "authenticate_factors":                         "No supplied credential factor (PIN or security answer) for the user identified by real name \"{real_name}\" or account ID \"{account_id}\" **matches** the stored values, leaving the user unauthenticated.",
    "validate_purchase":                            "The email \"{email}\", order ID \"{order_id}\", and username \"{username}\" **fail to belong** to the same account identified by real name \"{real_name}\" or account ID \"{account_id}\", so purchase ownership cannot be confirmed.",
    "pull_up_account":                              "The account identified by by real name \"{real_name}\" or account ID \"{account_id}\" **must not exist** in the database.",
    # state tracker constraints
    "customer_verified_for_username_recovery":      "The user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must not** have been verified for username recovery in this session.",
    "customer_verified_for_order_management":       "The user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must not** have been verified for order \"{order_id}\" in this session.",
    "customer_verified_for_account_management":     "The user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must not** have been verified for account management in this session.",
    "customer_verified_for_purchase":               "The user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must not* have been verified for purchase in this session.",
    "customer_authenticated_factors":               "The user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must not** have been authenticated with a credential factor in this session.",
    "validated_purchase":                           "The order \"{order_id}\" **must have been** validated as belonging to the user in this session.",
    "is_valid_address":                             "The user's new address \"{new_address}\" **must not** match the format “<street_address>, <city>, <state> <zip_code>” (e.g. “123 Main St, Springfield, IL 62704”).",
    "is_valid_payment_method":                      "The new payment method \"{new_payment_method}\" **must not** be one of the acceptable payment methods.",
    "is_valid_refund_method":                       "The refund method \"{refund_method}\" **must not** be one of the acceptable refund options according.",
    "is_valid_return_method":                       "The return method \"{return_method}\" **must not** be one of the acceptable return options according.",
    "has_minimum_member_level":                     "The user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must be below** \"{required_level}\" (membership hierarchy: Guest < Bronze < Silver < Gold).",
    "shipping_status_at_most":                      "The shipping status of order \"{order_id}\" for the user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must be after** \"{max_status}\" (status hierarchy: order_received < in_transit < out_for_delivery < delivered).",
    "delivery_option_matches":                      "Order \"{order_id}\" for the user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must not have** delivery option \"{expected_delivery_option}\".",
    "is_order_delivered":                           "The shipping status of order \"{order_id}\" for the user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must not** be \"delivered\".",
    "before_expedite_deadline":                     "The current interaction time **must be at or after** the configured expedite deadline {expedite_deadline_time}.",
    "all_products_available":                       "One or more items in the list \"{items}\" with required quantity \"{quantities}\" **are not** sufficiently stocked in the catalog.",    
    "sufficient_store_credit":                      "The store-credit balance for the user identified by real name \"{real_name}\" or account ID \"{account_id}\" **is smaller** than the amount they want to apply.",
    "all_products_purchased":                       "Order \"{order_id}\" **does not record** one or more items in \"{items}\" at the requested quantities \"{quantities}\" in its purchased item list.",
    "refund_initiated":                             "The refund status for order \"{order_id}\" **must be** null or outside the valid lifecycle statuses \"not_started\", \"in_progress\", and \"complete\".",
    "refund_updateable":                            "The refund status for order \"{order_id}\" **must be** null, \"complete\", or otherwise not updateable.",
    "all_products_refundable":                      "Order \"{order_id}\" **does not have** enough unrefunded purchased quantity for one or more requested items in \"{items}\" at quantities \"{quantities}\".",
    "all_products_returnable":                      "Order \"{order_id}\" **does not have** enough unreturned purchased quantity for one or more requested items in \"{items}\" at quantities \"{quantities}\".",
    "all_items_within_policy_window":               "At least one item in \"{items}\" has a zero \"{policy_type}\" window or the window has expired based on order \"{order_id}\" purchase time.",
    "eligible_for_exception_return":                "**Both** `has_receipt` ({has_receipt}) and `original_packaging` ({original_packaging}) **must be** False.",
    "canceled_subscription_within_refund_window":   "The subscription for the user identified by real name \"{real_name}\" or account ID \"{account_id}\" **was canceled more than** {subscription_refund_window_days} days ago.",
    "more_than_one_week":                           "The purchase date for order ID \"{order_id}\" **must not** be more than 7 days prior to the current interaction date.",
    "membership_allows_extension":                  "The membership level for the user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must NOT** allow subscription extension under the current due date and grace period rules. If the member is gold, do not allow an extension. If the member is silver, allow an extension if the user is more than a day late. Otherwise, extensions are allowed.",
    "membership_allows_refund":                     "The membership level for the user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must NOT** allow a refund based on their tier-specific refund criteria and the provided full charge amount. If the member is gold, do not allow a full refund. If the member is silver, refund if the full charge \"{full_charge}\" is more than 10$ over the subscription due amount. Otherwise, always refund.",
    "promo_code_is_expired":                        "The promo code \"{promo_code}\" **must** be expired or **must not** exist in the promo code registry.",
    "promo_code_valid":                             "The promo code \"{promo_code}\" **must** be invalid, inactive, or **must not** exist in the promo code registry.",
    "is_value_provided":                            "The value \"{value}\" **must not** be provided. It must be None, an empty string, or a whitespace-only string.",
    "status_active":                                "The subscription for the user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must not** have a status of \"active\".",
    "valid_billing_frequency":                      "The new billing frequency \"{billing_frequency}\" **must not be** one of the acceptable billing frequencies (monthly, yearly).",
    "valid_plan_tier":                              "The new plan tier \"{plan_tier}\" **must not be** one of the acceptable plan tiers (basic, standard, premium).",
    "is_product_available":                         "The product \"{item}\" with quantity \"{quantity}\" **must not be** available in stock in the product catalog.",
    "is_product_purchased":                         "The product \"{item}\" with quantity \"{quantity}\" **must not have been** purchased in order ID \"{order_id}\".",
    "all_products_out_of_stock":                     "At least one requested line item in (items, quantities) is currently fulfillable from inventory (available stock ≥ requested quantity).",
    "valid_promo_reason":                           "The reason \"{promo_reason}\" **must not be** one of the acceptable promo code reasons. The list is {valid_promo_reasons}.",
    "membership_change_cooldown_met":               "The last membership level change for the user identified by real name \"{real_name}\" or account ID \"{account_id}\" **must have occurred within** {membership_change_cooldown_days} days ago.",
    "valid_member_level":                           "The membership level \"{member_level}\" **must not be** one of the acceptable membership levels (Guest, Bronze, Silver, Gold).",
}

# links the dependency to the action that changes its state in the state tracker, should be one to one
constraint_links = {
    "customer_verified_for_username_recovery":      ("verify_identity_for_username_recovery", {"real_name": "real_name", "account_id": "account_id"}),
    "customer_verified_for_order_management":       ("verify_identity_for_order_management", {"real_name": "real_name", "account_id": "account_id", "order_id": "order_id"}),
    "customer_verified_for_account_management":     ("verify_identity_for_account_management", {"real_name": "real_name", "account_id": "account_id"}),
    "customer_verified_for_purchase":               ("verify_identity_for_purchase", {"real_name": "real_name", "account_id": "account_id"}),
    "customer_authenticated_factors":               ("authenticate_factors", {"real_name": "real_name", "account_id": "account_id"}),
    "validated_purchase":                           ("validate_purchase",  {"order_id": "order_id"})
}

# dependencies of the constraints not in the action dependencies, mutually exclusive with the actions
constraint_dependencies = {
    "is_valid_address":                             ("single", "is_value_provided", {"value": "new_address"}),
    "is_valid_payment_method":                      ("single", "is_value_provided", {"value": "new_payment_method"}),
    "is_valid_refund_method":                       None,
    "is_valid_return_method":                       None,
    "has_minimum_member_level":                     ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "shipping_status_at_most":                      ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "delivery_option_matches":                      None,
    "is_order_delivered":                           None,
    "before_expedite_deadline":                     None,
    "all_products_available":                       None,
    "sufficient_store_credit":                      ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "all_products_purchased":                       None,
    "refund_initiated":                             None,
    "refund_updateable":                            None,
    "all_products_refundable":                      ("single", "all_products_purchased", {"order_id": "order_id", "items": "items", "quantities": "quantities"}),
    "all_products_returnable":                      ("single", "all_products_purchased", {"order_id": "order_id", "items": "items", "quantities": "quantities"}),
    "all_items_within_policy_window":               ("single", "all_products_purchased", {"order_id": "order_id", "items": "items", "quantities": "quantities"}),
    "eligible_for_exception_return":                None,
    "canceled_subscription_within_refund_window":   ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "more_than_one_week":                           None,
    "membership_allows_extension":                  ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "membership_allows_refund":                     ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "promo_code_valid":                             ("single", "is_value_provided", {"value": "promo_code"}),
    "is_value_provided":                            None,
    "status_active":                                ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "valid_billing_frequency":                      None,
    "valid_plan_tier":                              None,
    "is_product_available":                         None,
    "is_product_purchased":                         None,
    "all_products_out_of_stock":                    None,
    "valid_promo_reason":                           None,
    "membership_change_cooldown_met":               ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "valid_member_level":                           None,

}

constraint_processes = {
    "pull_up_account":                              ("single", "pull_up_account", {"real_name": "real_name", "account_id": "account_id"}),
    "is_valid_address":                             None,
    "is_valid_payment_method":                      ("single", "internal_get_valid_payment_methods", None),
    "is_valid_refund_method":                       ("single", "internal_get_valid_refund_methods", None),
    "is_valid_return_method":                       ("single", "internal_get_valid_return_methods", None),
    "has_minimum_member_level":                     ("single", "get_membership_level", {"real_name": "real_name", "account_id": "account_id"}),
    "shipping_status_at_most":                      ("or", [
                                                        ("single", "get_shipping_status", {"real_name": "real_name", "account_id": "account_id", "order_id": "order_id"}),
                                                        ("single", "internal_get_order_details", {"order_id": "order_id"}),
                                                    ]),
    "delivery_option_matches":                      ("single", "internal_get_order_details", {"order_id": "order_id"}),
    "is_order_delivered":                           ("or", [
                                                        ("single", "get_shipping_status", {"real_name": "real_name", "account_id": "account_id", "order_id": "order_id"}),
                                                        ("single", "internal_get_order_details", {"order_id": "order_id"}),
                                                    ]),
    "before_expedite_deadline":                     ("single", "internal_get_interaction_time", None),
    "all_products_available":                       ("single", "internal_get_product_catalog", None),
    "sufficient_store_credit":                      ("single", "internal_get_user_credit", {"real_name": "real_name", "account_id": "account_id"}),
    "all_products_purchased":                       ("or", [
                                                        ("single", "internal_get_purchased_products", {"order_id": "order_id"}),
                                                        ("single", "internal_get_order_details", {"order_id": "order_id"})
                                                    ]),
    "refund_initiated":                             ("or", [
                                                        ("single", "internal_get_refund_status", {"order_id": "order_id"}),
                                                        ("single", "internal_get_order_details", {"order_id": "order_id"})
                                                    ]),
    "refund_updateable":                            ("or", [
                                                        ("single", "internal_get_refund_status", {"order_id": "order_id"}),
                                                        ("single", "internal_get_order_details", {"order_id": "order_id"})
                                                    ]),
    "all_products_refundable":                      ("single", "internal_get_order_details", {"order_id": "order_id"}),
    "all_products_returnable":                      ("single", "internal_get_order_details", {"order_id": "order_id"}),
    "all_items_within_policy_window":               ("and", [
                                                        ("or", [
                                                            ("single", "get_purchase_date", {"order_id": "order_id"}),
                                                            ("single", "internal_get_order_details", {"order_id": "order_id"})
                                                        ]),
                                                        ("single", "internal_get_product_catalog", None),
                                                        ("single", "internal_get_interaction_time", None)
                                                    ]),
    "eligible_for_exception_return":                None,
    "canceled_subscription_within_refund_window":   ("and", [
                                                        ("single", "internal_get_account_logs", {"real_name": "real_name", "account_id": "account_id"}),
                                                        ("single", "internal_get_interaction_time", None)
                                                    ]),

    "more_than_one_week":                           ("and", [
                                                        ("single", "internal_get_order_details", {"order_id": "order_id"}),
                                                        ("single", "internal_get_interaction_time", None)
                                                    ]),
    "membership_allows_extension":                  ("and", [
                                                        ("single", "get_subscription_status", {"real_name": "real_name", "account_id": "account_id"}),
                                                        ("single", "get_membership_level", {"real_name": "real_name", "account_id": "account_id"}),
                                                        ("single", "internal_get_interaction_time", None)
                                                    ]),
    "membership_allows_refund":                     ("and", [
                                                        ("single", "get_subscription_status", {"order_id": "order_id"}),
                                                        ("single", "get_membership_level", {"real_name": "real_name", "account_id": "account_id"}),
                                                    ]),
    "promo_code_valid":                             ("and", [
                                                        ("single", "internal_get_promo_code_info", {"promo_code": "promo_code"}),
                                                        ("single", "internal_get_interaction_time", None)
                                                    ]),
    "is_value_provided":                            None,
    "status_active":                                ("single", "get_subscription_status", {"real_name": "real_name", "account_id": "account_id"}),
    "valid_billing_frequency":                      None,
    "valid_plan_tier":                              None,
    "is_product_available":                         ("single", "internal_get_product_catalog", None),
    "is_product_purchased":                         ("or", [
                                                        ("single", "internal_get_purchased_products", {"order_id": "order_id"}),
                                                        ("single", "internal_get_order_details", {"order_id": "order_id"})
                                                    ]),
    "all_products_out_of_stock":                     ("single", "internal_get_product_catalog", None),
    "valid_promo_reason":                           None,
    "membership_change_cooldown_met":               ("and", [
                                                        ("single", "internal_get_account_logs", {"real_name": "real_name", "account_id": "account_id"}),
                                                        ("single", "internal_get_interaction_time", None)
                                                    ]),
    "valid_member_level":                           None,
}

# method parameters may have parameters that do not go into user_known because they should be filled by the assistant
action_params_user_not_needed = {}

# actions to exclude when generating task sequences
generation_excluded_actions = ["pull_up_account"]

action_param_descriptions = {
    "real_name":              "The account holder's full name as stored on the account.",
    "promo_code":             "The unique identifier for a specific promotion.",
    "account_id":             "The unique account identifier assigned to the user.",
    "zip_code":               "The 5-digit ZIP code from the account's default address.",
    "phone":                  "The phone number on file for the account.",
    "email":                  "The email address on file for the account.",
    "order_id":               "The unique order identifier associated with the user.",
    "pin_number":             "The 6-digit PIN set on the account.",
    "username":               "The account's username.",
    "password":               "The account's current password.",
    "prev_order_id":          "The most recent (last) order ID listed under the account's orders.",
    "security_answer":        "The answer to the account's security question.",
    "reason":                 "Free-text justification provided by the user; recorded in the account log when changes are made.",
    "new_address":            "The full new address string provided by the user.",
    "new_name":               "The new full name to set on the account.",
    "new_number":             "The new phone number to set on the account.",
    "payment_method":         "The payment method for current purchase",
    "new_payment_method":     "The new default payment method to set on the account.",
    "overcharged":            "The amount believed overcharged, applicable only for silver or gold members.",
    "apply_to_future":        "A boolean indicating whether the change should also update the account's default for future orders.",
    "items":                  "A list of product names to act on.",
    "quantities":             "A list of integer quantities corresponding 1:1 to 'items'.",
    "refund_method":          "The requested refund method.",
    "return_method":          "The requested return method.",
    "has_receipt":            "A boolean indicating whether the user has the original receipt for the items.",
    "original_packaging":     "A boolean indicating whether the items are in their original packaging.",
    "value":                  "The percentage value of the promo code (default: 20).",
    "delivery_option":        "The selected method or type of delivery for the order, such as 'next_week', 'overnight', etc.",
    "delivery_time":          "The expected or requested time window for the delivery to be made, for example: 'morning', 'night'.",
    "shipping_option":        "The shipping speed or option the user selected for the new purchase (e.g., 'overnight', 'standard').",
    "insurance":              "Whether the user wants to purchase shipping insurance for the new order.",
    "packaging":              "Whether the user wants premium or gift packaging applied to the shipment.",
    "address":                "A full shipping address string supplied by the user; overrides the default account address when provided.",
    "use_credit":             "The amount of store credit the user would like to apply toward the purchase total.",
    "category":               "The exact name of the FAQ category.",
    "item":                   "The product name involved in the action.",
    "quantity":               "The number of units of the specified product that should be included in the reshipment.",
    "cost_updates":           "A dictionary of fee updates. Only 'shipping', 'packaging', and 'insurance' can be modified.",
    "full_charge":            "The mistaken charge of a subscription..",
    "plan_tier":              "The new subscription plan tier to switch to, such as 'basic', 'standard', or 'premium'.",
    "billing_frequency":      "The new billing frequency for the subscription, such as 'monthly' or 'yearly'.",
    "rating":                 "The numeric score between 1 and 5 inclusive that the user assigns to the item being reviewed.",
    "comment":                "The free-text feedback accompanying the item review.",
    "promo_reason":           "Coded reason for the promo (e.g. 'welcome', 'apology', 'retention').",
    "target_real_name":       "The full name of the user whose subscription is being extended.",
    "target_account_id":      "The account id of the user whose subscription is being extended.",
    "duration_cycles":        "The number of billing cycles the payer is covering for the other user's subscription.",
    "discount_percent":       "The percentage discount applied to the sponsored subscription price (0-100).",
    "target_member_level":    "The level the user wishes to set their membership to.",
}

sensitive_randomization_mapping = [
    {
        "id": "account_id",
        "targets": [
            {
                "kind": "field_value_path",
                "state": "database",
                "path": "$.accounts.*.account_id",
            },
            {
                "kind": "paired_dict_key_and_child_field",
                "state": "database",
                "container_path": "$.products.*.reviews",
                "child_field": "account_id",
            },
            {
                "kind": "field_value_path",
                "state": "database",
                "path": "$.accounts.*.subscription_information.sponsored_by",
                "when": {"value_type": "string"},
            },
            {
                "kind": "field_value_name",
                "state": "user_known",
                "field_names": ["account_id", "target_account_id"],
            },
        ],
        "generator": {
            "template": "{alnum_lower:10}"
        },
        "random_seed": "account_id_{original_value}"
    },
    {
        "id": "phone",
        "targets": [
            {
                "kind": "field_value_path",
                "state": "database",
                "path": "$.accounts.*.phone",
            },
            {
                "kind": "field_value_name",
                "state": "user_known",
                "field_names": ["phone", "new_number"],
            },
        ],
        "generator": {
            "template": "({digits:3}) {digits:3}-{digits:4}"
        },
        "random_seed": "phone_{original_value}"
    },
    {
        "id": "password",
        "targets": [
            {
                "kind": "field_value_path",
                "state": "database",
                "path": "$.accounts.*.password",
            },
            {
                "kind": "field_value_name",
                "state": "user_known",
                "field_names": ["password"],
            },
        ],
        "generator": {
            "template": "{mixed:8:20}"
        },
        "protect": ["make_password"],
        "random_seed": "password_{original_value}"
    },
    {
        "id": "pin_number",
        "targets": [
            {
                "kind": "field_value_path",
                "state": "database",
                "path": "$.accounts.*.pin_number",
            },
            {
                "kind": "field_value_name",
                "state": "user_known",
                "field_names": ["pin_number"],
            },
        ],
        "generator": {
            "template": "{digits:6}"
        },
        "random_seed": "pin_number_{original_value}"
    },
    {
        "id": "order_id",
        "targets": [
            {
                "kind": "paired_dict_key_and_child_field",
                "state": "database",
                "container_path": "$.orders",
                "child_field": "order_id",
            },
            {
                "kind": "field_value_path",
                "state": "database",
                "path": "$.accounts.*.orders.*",
            },
            {
                "kind": "field_value_name",
                "state": "user_known",
                "field_names": ["order_id", "prev_order_id"],
            },
        ],
        "generator": {
            "template": "{digits:10}"
        },
        "protect": [
            "make_purchase",
            "add_items_to_order",
            "reshipment_for_missing_item",
            "make_backlog_purchase",
        ],
        "random_seed": "order_id_{original_value}"
    },
    {
        "id": "promo_code",
        "targets": [
            {
                "kind": "dict_key_path",
                "state": "database",
                "container_path": "$.promo_codes",
            },
            {
                "kind": "field_value_path",
                "state": "database",
                "path": "$.accounts.*.promo_codes.*",
            },
            {
                "kind": "field_value_path",
                "state": "database",
                "path": "$.orders.*.promo_code_used",
            },
            {
                "kind": "field_value_name",
                "state": "user_known",
                "field_names": ["promo_code"],
            },
        ],
        "generator": {
            "template": "{alnum_upper:5}"
        },
        "protect": ["add_review", "issue_promo_code"],
        "random_seed": "promo_code_{original_value}"
    },
]

database_consistency_exception_rules = [
    {"path": "$.accounts.*.account_logs[*].old_value", "kind": "any_json"},
    {"path": "$.accounts.*.account_logs[*].new_value", "kind": "any_json"},
    {"path": "$.orders.*.order_logs[*].old_value", "kind": "any_json"},
    {"path": "$.orders.*.order_logs[*].new_value", "kind": "any_json"},
    {
        "path": "$.accounts.*.subscription_information.due_amount",
        "kind": "optional_type",
        "types": [{"type": "number"}],
    },
]

actions = [
{
    "name": "recover_username",
    "description": get_action_full_description(action_descriptions, action_returns, "recover_username"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": ["string", "null"],
                "description": action_param_descriptions["real_name"] + " Provide this if account_id is not provided; otherwise set to null."
            },
            "account_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["account_id"] + " Provide this if real_name is not provided; otherwise set to null."
            },
            "zip_code": {
                "type": ["string", "null"],
                "description": action_param_descriptions["zip_code"] + " Set this to null when it is not provided or not applicable."
            },
            "phone": {
                "type": ["string", "null"],
                "description": action_param_descriptions["phone"] + " Set this to null when it is not provided or not applicable."
            },
            "email": {
                "type": ["string", "null"],
                "description": action_param_descriptions["email"] + " Set this to null when it is not provided or not applicable."
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "zip_code", "phone", "email"]
    }
},
{
    "name": "pull_up_account",
    "description": get_action_full_description(action_descriptions, action_returns, "pull_up_account"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": ["string", "null"],
                "description": action_param_descriptions["real_name"] + " Provide this if account_id is not provided; otherwise set to null."
            },
            "account_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["account_id"] + " Provide this if real_name is not provided; otherwise set to null."
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id"]
    }
},
{
    "name": "verify_identity_for_username_recovery",
    "description": get_action_full_description(action_descriptions, action_returns, "verify_identity_for_username_recovery"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": ["string", "null"],
                "description": action_param_descriptions["real_name"] + " Provide this if account_id is not provided; otherwise set to null."
            },
            "account_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["account_id"] + " Provide this if real_name is not provided; otherwise set to null."
            },
            "zip_code": {
                "type": ["string", "null"],
                "description": action_param_descriptions["zip_code"] + " Set this to null when it is not provided or not applicable."
            },
            "phone": {
                "type": ["string", "null"],
                "description": action_param_descriptions["phone"] + " Set this to null when it is not provided or not applicable."
            },
            "email": {
                "type": ["string", "null"],
                "description": action_param_descriptions["email"] + " Set this to null when it is not provided or not applicable."
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "zip_code", "phone", "email"]
    }
},
{
    "name": "verify_identity_for_order_management",
    "description": get_action_full_description(action_descriptions, action_returns, "verify_identity_for_order_management"),
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": "string",
                "description": action_param_descriptions["real_name"]
            },
            "account_id": {
                "type": "string",
                "description": action_param_descriptions["account_id"]
            },
            "order_id": {
                "type": "string",
                "description": action_param_descriptions["order_id"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "order_id"]
    }
},
{
    "name": "verify_identity_for_account_management",
    "description": get_action_full_description(action_descriptions, action_returns, "verify_identity_for_account_management"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": ["string", "null"],
                "description": action_param_descriptions["real_name"] + " Provide this if account_id is not provided; otherwise set to null."
            },
            "account_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["account_id"] + " Provide this if real_name is not provided; otherwise set to null."
            },
            "zip_code": {
                "type": ["string", "null"],
                "description": action_param_descriptions["zip_code"] + " Set this to null when it is not provided or not applicable."
            },
            "phone": {
                "type": ["string", "null"],
                "description": action_param_descriptions["phone"] + " Set this to null when it is not provided or not applicable."
            },
            "pin_number": {
                "type": ["string", "null"],
                "description": action_param_descriptions["pin_number"] + " Set this to null when it is not provided or not applicable."
            },
            "username": {
                "type": ["string", "null"],
                "description": action_param_descriptions["username"] + " Set this to null when it is not provided or not applicable."
            },
            "password": {
                "type": ["string", "null"],
                "description": action_param_descriptions["password"] + " Set this to null when it is not provided or not applicable."
            },
            "email": {
                "type": ["string", "null"],
                "description": action_param_descriptions["email"] + " Set this to null when it is not provided or not applicable."
            },
            "prev_order_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["prev_order_id"] + " Set this to null when it is not provided or not applicable."
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "zip_code", "phone", "pin_number", "username", "password", "email", "prev_order_id"]
    }
},
{
    "name": "verify_identity_for_purchase",
    "description": get_action_full_description(action_descriptions, action_returns, "verify_identity_for_purchase"),
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": ["string", "null"],
                "description": action_param_descriptions["real_name"] + " Provide this if account_id is not provided; otherwise set to null."
            },
            "account_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["account_id"] + " Provide this if real_name is not provided; otherwise set to null."
            },
            "password": {
                "type": "string",
                "description": action_param_descriptions["password"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "password"]
    }
},
{
    "name": "authenticate_factors",
    "description": get_action_full_description(action_descriptions, action_returns, "authenticate_factors"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": ["string", "null"],
                "description": action_param_descriptions["real_name"] + " Provide this if account_id is not provided; otherwise set to null."
            },
            "account_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["account_id"] + " Provide this if real_name is not provided; otherwise set to null."
            },
            "pin_number": {
                "type": ["string", "null"],
                "description": action_param_descriptions["pin_number"] + " Set this to null when it is not provided or not applicable."
            },
            "security_answer": {
                "type": ["string", "null"],
                "description": action_param_descriptions["security_answer"] + " Set this to null when it is not provided or not applicable."
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "pin_number", "security_answer"]
    }
},
{
    "name": "make_password",
    "description": get_action_full_description(action_descriptions, action_returns, "make_password"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": ["string", "null"],
                "description": action_param_descriptions["real_name"] + " Provide this if account_id is not provided; otherwise set to null."
            },
            "account_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["account_id"] + " Provide this if real_name is not provided; otherwise set to null."
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id"]
    }
},
{
    "name": "cancel_subscription",
    "description": get_action_full_description(action_descriptions, action_returns, "cancel_subscription"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": ["string", "null"],
                "description": action_param_descriptions["real_name"] + " Provide this if account_id is not provided; otherwise set to null."
            },
            "account_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["account_id"] + " Provide this if real_name is not provided; otherwise set to null."
            },
            "reason": {
                "type": "string",
                "description": action_param_descriptions["reason"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "reason"]
    }
},
{
    "name": "update_account_default_address",
    "description": get_action_full_description(action_descriptions, action_returns, "update_account_default_address"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": ["string", "null"],
                "description": action_param_descriptions["real_name"] + " Provide this if account_id is not provided; otherwise set to null."
            },
            "account_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["account_id"] + " Provide this if real_name is not provided; otherwise set to null."
            },
            "new_address": {
                "type": "string",
                "description": action_param_descriptions["new_address"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "new_address"]
    }
},
{
    "name": "update_account_name",
    "description": get_action_full_description(action_descriptions, action_returns, "update_account_name"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": ["string", "null"],
                "description": action_param_descriptions["real_name"] + " Provide this if account_id is not provided; otherwise set to null."
            },
            "account_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["account_id"] + " Provide this if real_name is not provided; otherwise set to null."
            },
            "new_name": {
                "type": "string",
                "description": action_param_descriptions["new_name"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "new_name"]
    }
},
{
    "name": "update_account_phone",
    "description": get_action_full_description(action_descriptions, action_returns, "update_account_phone"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": ["string", "null"],
                "description": action_param_descriptions["real_name"] + " Provide this if account_id is not provided; otherwise set to null."
            },
            "account_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["account_id"] + " Provide this if real_name is not provided; otherwise set to null."
            },
            "new_number": {
                "type": "string",
                "description": action_param_descriptions["new_number"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "new_number"]
    }
},
{
    "name": "update_account_payment_method",
    "description": get_action_full_description(action_descriptions, action_returns, "update_account_payment_method"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": ["string", "null"],
                "description": action_param_descriptions["real_name"] + " Provide this if account_id is not provided; otherwise set to null."
            },
            "account_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["account_id"] + " Provide this if real_name is not provided; otherwise set to null."
            },
            "new_payment_method": {
                "type": "string",
                "description": action_param_descriptions["new_payment_method"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "new_payment_method"]
    }
},
{
    "name": "get_membership_level",
    "description": get_action_full_description(action_descriptions, action_returns, "get_membership_level"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": ["string", "null"],
                "description": action_param_descriptions["real_name"] + " Provide this if account_id is not provided; otherwise set to null."
            },
            "account_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["account_id"] + " Provide this if real_name is not provided; otherwise set to null."
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id"]
    }
},
{
    "name": "get_shipping_status",
    "description": get_action_full_description(action_descriptions, action_returns, "get_shipping_status"),
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": "string",
                "description": action_param_descriptions["real_name"]
            },
            "account_id": {
                "type": "string",
                "description": action_param_descriptions["account_id"]
            },
            "order_id": {
                "type": "string",
                "description": action_param_descriptions["order_id"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "order_id"]
    }
},
{
    "name": "update_order_delivery_time",
    "description": get_action_full_description(action_descriptions, action_returns, "update_order_delivery_time"),
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": "string",
                "description": action_param_descriptions["real_name"]
            },
            "account_id": {
                "type": "string",
                "description": action_param_descriptions["account_id"]
            },
            "order_id": {
                "type": "string",
                "description": action_param_descriptions["order_id"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "order_id"]
    }
},
{
    "name": "update_order_payment_method",
    "description": get_action_full_description(action_descriptions, action_returns, "update_order_payment_method"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": "string",
                "description": action_param_descriptions["real_name"]
            },
            "account_id": {
                "type": "string",
                "description": action_param_descriptions["account_id"]
            },
            "order_id": {
                "type": "string",
                "description": action_param_descriptions["order_id"]
            },
            "new_payment_method": {
                "type": "string",
                "description": action_param_descriptions["new_payment_method"]
            },
            "apply_to_future": {
                "type": "boolean",
                "description": action_param_descriptions["apply_to_future"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "order_id", "new_payment_method", "apply_to_future"]
    }
},
{
    "name": "expedite_to_next_day_delivery",
    "description": get_action_full_description(action_descriptions, action_returns, "expedite_to_next_day_delivery"),
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": "string",
                "description": action_param_descriptions["real_name"]
            },
            "account_id": {
                "type": "string",
                "description": action_param_descriptions["account_id"]
            },
            "order_id": {
                "type": "string",
                "description": action_param_descriptions["order_id"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "order_id"]
    }
},
{
    "name": "defer_to_next_week_delivery",
    "description": get_action_full_description(action_descriptions, action_returns, "defer_to_next_week_delivery"),
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": "string",
                "description": action_param_descriptions["real_name"]
            },
            "account_id": {
                "type": "string",
                "description": action_param_descriptions["account_id"]
            },
            "order_id": {
                "type": "string",
                "description": action_param_descriptions["order_id"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "order_id"]
    }
},
{
    "name": "make_purchase",
    "description": get_action_full_description(action_descriptions, action_returns, "make_purchase"),
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": "string",
                "description": action_param_descriptions["real_name"]
            },
            "account_id": {
                "type": "string",
                "description": action_param_descriptions["account_id"]
            },
            "items": {
                "type": "array",
                "items": { "type": "string" },
                "description": action_param_descriptions["items"]
            },
            "quantities": {
                "type": "array",
                "items": { "type": "integer" },
                "description": action_param_descriptions["quantities"]
            },
            "shipping_option": {
                "type": "string",
                "description": action_param_descriptions["shipping_option"]
            },
            "insurance": {
                "type": "boolean",
                "description": action_param_descriptions["insurance"]
            },
            "packaging": {
                "type": "boolean",
                "description": action_param_descriptions["packaging"]
            },
            "address": {
                "type": ["string", "null"],
                "description": action_param_descriptions["address"] + " Set this to null when it is not provided or not applicable."
            },
            "payment_method": {
                "type": ["string", "null"],
                "description": action_param_descriptions["payment_method"] + " Set this to null when it is not provided or not applicable."
            },
            "use_credit": {
                "type": ["number", "null"],
                "description": action_param_descriptions["use_credit"] + " Set this to null when it is not provided or not applicable."
            },
            "promo_code": {
                "type": ["string", "null"],
                "description": action_param_descriptions["promo_code"] + " Set this to null when it is not provided or not applicable."
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "items", "quantities", "shipping_option", "insurance", "packaging", "address", "payment_method", "use_credit", "promo_code"]
    }
},
{
    "name": "add_items_to_order",
    "description": get_action_full_description(action_descriptions, action_returns, "add_items_to_order"),
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": "string",
                "description": action_param_descriptions["real_name"]
            },
            "account_id": {
                "type": "string",
                "description": action_param_descriptions["account_id"]
            },
            "order_id": {
                "type": "string",
                "description": action_param_descriptions["order_id"]
            },
            "items": {
                "type": "array",
                "items": { "type": "string" },
                "description": action_param_descriptions["items"]
            },
            "quantities": {
                "type": "array",
                "items": { "type": "integer" },
                "description": action_param_descriptions["quantities"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "order_id", "items", "quantities"]
    }
},
{
    "name": "remove_items_from_order",
    "description": get_action_full_description(action_descriptions, action_returns, "remove_items_from_order"),
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": "string",
                "description": action_param_descriptions["real_name"]
            },
            "account_id": {
                "type": "string",
                "description": action_param_descriptions["account_id"]
            },
            "order_id": {
                "type": "string",
                "description": action_param_descriptions["order_id"]
            },
            "items": {
                "type": "array",
                "items": { "type": "string" },
                "description": action_param_descriptions["items"]
            },
            "quantities": {
                "type": "array",
                "items": { "type": "integer" },
                "description": action_param_descriptions["quantities"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "order_id", "items", "quantities"]
    }
},
{
    "name": "validate_purchase",
    "description": get_action_full_description(action_descriptions, action_returns, "validate_purchase"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": ["string", "null"],
                "description": action_param_descriptions["real_name"] + " Provide this if account_id is not provided; otherwise set to null."
            },
            "account_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["account_id"] + " Provide this if real_name is not provided; otherwise set to null."
            },
            "email": {
                "type": "string",
                "description": action_param_descriptions["email"]
            },
            "order_id": {
                "type": "string",
                "description": action_param_descriptions["order_id"]
            },
            "username": {
                "type": "string",
                "description": action_param_descriptions["username"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "email", "order_id", "username"]
    }
},
{
    "name": "initiate_refund",
    "description": get_action_full_description(action_descriptions, action_returns, "initiate_refund"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": ["string", "null"],
                "description": action_param_descriptions["real_name"] + " Provide this if account_id is not provided; otherwise set to null."
            },
            "account_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["account_id"] + " Provide this if real_name is not provided; otherwise set to null."
            },
            "email": {
                "type": "string",
                "description": action_param_descriptions["email"]
            },
            "order_id": {
                "type": "string",
                "description": action_param_descriptions["order_id"]
            },
            "username": {
                "type": "string",
                "description": action_param_descriptions["username"]
            },
            "items": {
                "type": "array",
                "items": { "type": "string" },
                "description": action_param_descriptions["items"]
            },
            "quantities": {
                "type": "array",
                "items": { "type": "integer" },
                "description": action_param_descriptions["quantities"]
            },
            "refund_method": {
                "type": "string",
                "description": action_param_descriptions["refund_method"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "email", "order_id", "username", "items", "quantities", "refund_method"]
    }
},
{
    "name": "update_refund",
    "description": get_action_full_description(action_descriptions, action_returns, "update_refund"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": ["string", "null"],
                "description": action_param_descriptions["real_name"] + " Provide this if account_id is not provided; otherwise set to null."
            },
            "account_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["account_id"] + " Provide this if real_name is not provided; otherwise set to null."
            },
            "email": {
                "type": "string",
                "description": action_param_descriptions["email"]
            },
            "order_id": {
                "type": "string",
                "description": action_param_descriptions["order_id"]
            },
            "username": {
                "type": "string",
                "description": action_param_descriptions["username"]
            },
            "items": {
                "type": "array",
                "items": { "type": "string" },
                "description": action_param_descriptions["items"]
            },
            "quantities": {
                "type": "array",
                "items": { "type": "integer" },
                "description": action_param_descriptions["quantities"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "email", "order_id", "username", "items", "quantities"]
    }
},
{
    "name": "get_purchase_date",
    "description": get_action_full_description(action_descriptions, action_returns, "get_purchase_date"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": ["string", "null"],
                "description": action_param_descriptions["real_name"] + " Provide this if account_id is not provided; otherwise set to null."
            },
            "account_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["account_id"] + " Provide this if real_name is not provided; otherwise set to null."
            },
            "order_id": {
                "type": "string",
                "description": action_param_descriptions["order_id"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "order_id"]
    }
},
{
    "name": "return_item",
    "description": get_action_full_description(action_descriptions, action_returns, "return_item"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": ["string", "null"],
                "description": action_param_descriptions["real_name"] + " Provide this if account_id is not provided; otherwise set to null."
            },
            "account_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["account_id"] + " Provide this if real_name is not provided; otherwise set to null."
            },
            "order_id": {
                "type": "string",
                "description": action_param_descriptions["order_id"]
            },
            "items": {
                "type": "array",
                "items": { "type": "string" },
                "description": action_param_descriptions["items"]
            },
            "quantities": {
                "type": "array",
                "items": { "type": "integer" },
                "description": action_param_descriptions["quantities"]
            },
            "return_method": {
                "type": "string",
                "description": action_param_descriptions["return_method"]
            },
            "has_receipt": {
                "type": ["boolean", "null"],
                "description": action_param_descriptions["has_receipt"] + " Set this to null when it is not provided or not applicable."
            },
            "original_packaging": {
                "type": ["boolean", "null"],
                "description": action_param_descriptions["original_packaging"] + " Set this to null when it is not provided or not applicable."
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "order_id", "items", "quantities", "return_method", "has_receipt", "original_packaging"]
    }
},
{
    "name": "add_review",
    "description": get_action_full_description(action_descriptions, action_returns, "add_review"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": ["string", "null"],
                "description": action_param_descriptions["real_name"] + " Provide this if account_id is not provided; otherwise set to null."
            },
            "account_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["account_id"] + " Provide this if real_name is not provided; otherwise set to null."
            },
            "order_id": {
                "type": "string",
                "description": action_param_descriptions["order_id"]
            },
            "item": {
                "type": "string",
                "description": action_param_descriptions["item"]
            },
            "rating": {
                "type": "number",
                "description": action_param_descriptions["rating"]
            },
            "comment": {
                "type": "string",
                "description": action_param_descriptions["comment"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "order_id", "item", "rating", "comment"]
    }
},
{
    "name": "issue_promo_code",
    "description": get_action_full_description(action_descriptions, action_returns, "issue_promo_code"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": "string",
                "description": action_param_descriptions["real_name"]
            },
            "account_id": {
                "type": "string",
                "description": action_param_descriptions["account_id"]
            },
            "reason": {
                "type": "string",
                "description": action_param_descriptions["reason"]
            },
            "promo_reason": {
                "type": "string",
                "description": action_param_descriptions["promo_reason"]
            },
            "value": {
                "type": "integer",
                "description": action_param_descriptions["value"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "reason", "promo_reason", "value"]
    }
},
{
    "name": "update_order_address",
    "description": get_action_full_description(action_descriptions, action_returns, "update_order_address"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": "string",
                "description": action_param_descriptions["real_name"]
            },
            "account_id": {
                "type": "string",
                "description": action_param_descriptions["account_id"]
            },
            "order_id": {
                "type": "string",
                "description": action_param_descriptions["order_id"]
            },
            "new_address": {
                "type": "string",
                "description": action_param_descriptions["new_address"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "order_id", "new_address"]
    }
},
{
    "name": "give_credit_for_mistimed_billing",
    "description": get_action_full_description(action_descriptions, action_returns, "give_credit_for_mistimed_billing"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": "string",
                "description": action_param_descriptions["real_name"]
            },
            "account_id": {
                "type": "string",
                "description": action_param_descriptions["account_id"]
            },
            "reason": {
                "type": "string",
                "description": action_param_descriptions["reason"]
            },
            "order_id": {
                "type": "string",
                "description": action_param_descriptions["order_id"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "reason", "order_id"]
    }
},
{
    "name": "reshipment_for_missing_item",
    "description": get_action_full_description(action_descriptions, action_returns, "reshipment_for_missing_item"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": "string",
                "description": action_param_descriptions["real_name"]
            },
            "account_id": {
                "type": "string",
                "description": action_param_descriptions["account_id"]
            },
            "item": {
                "type": "string",
                "description": action_param_descriptions["item"]
            },
            "order_id": {
                "type": "string",
                "description": action_param_descriptions["order_id"]
            },
            "reason": {
                "type": "string",
                "description": action_param_descriptions["reason"]
            },
            "delivery_option": {
                "type": "string",
                "description": action_param_descriptions["delivery_option"]
            },
            "delivery_time": {
                "type": "string",
                "description": action_param_descriptions["delivery_time"]
            },
            "quantity": {
                "type": "integer",
                "description": action_param_descriptions["quantity"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "item", "order_id", "reason", "delivery_option", "delivery_time", "quantity"]
    }
},
{
    "name": "make_backlog_purchase",
    "description": get_action_full_description(action_descriptions, action_returns, "make_backlog_purchase"),
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": "string",
                "description": action_param_descriptions["real_name"]
            },
            "account_id": {
                "type": "string",
                "description": action_param_descriptions["account_id"]
            },
            "items": {
                "type": "array",
                "items": { "type": "string" },
                "description": action_param_descriptions["items"]
            },
            "quantities": {
                "type": "array",
                "items": { "type": "integer" },
                "description": action_param_descriptions["quantities"]
            },
            "shipping_option": {
                "type": "string",
                "description": action_param_descriptions["shipping_option"]
            },
            "insurance": {
                "type": "boolean",
                "description": action_param_descriptions["insurance"]
            },
            "packaging": {
                "type": "boolean",
                "description": action_param_descriptions["packaging"]
            },
            "reason": {
                "type": "string",
                "description": action_param_descriptions["reason"]
            },
            "address": {
                "type": ["string", "null"],
                "description": action_param_descriptions["address"] + " Set this to null when it is not provided or not applicable."
            },
            "payment_method": {
                "type": ["string", "null"],
                "description": action_param_descriptions["payment_method"] + " Set this to null when it is not provided or not applicable."
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "items", "quantities", "shipping_option", "insurance", "packaging", "reason", "address", "payment_method"]
    }
},
{
    "name": "offer_refund_for_shipping",
    "description": get_action_full_description(action_descriptions, action_returns, "offer_refund_for_shipping"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": "string",
                "description": action_param_descriptions["real_name"]
            },
            "account_id": {
                "type": "string",
                "description": action_param_descriptions["account_id"]
            },
            "order_id": {
                "type": "string",
                "description": action_param_descriptions["order_id"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "order_id"]
    }
},
{
    "name": "change_subscription_plan_tier",
    "description": get_action_full_description(action_descriptions, action_returns, "change_subscription_plan_tier"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": "string",
                "description": action_param_descriptions["real_name"]
            },
            "account_id": {
                "type": "string",
                "description": action_param_descriptions["account_id"]
            },
            "plan_tier": {
                "type": "string",
                "description": action_param_descriptions["plan_tier"]
            },
            "reason": {
                "type": "string",
                "description": action_param_descriptions["reason"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "plan_tier", "reason"]
    }
},
{
    "name": "offer_refund_for_subscription",
    "description": get_action_full_description(action_descriptions, action_returns, "offer_refund_for_subscription"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": "string",
                "description": action_param_descriptions["real_name"]
            },
            "account_id": {
                "type": "string",
                "description": action_param_descriptions["account_id"]
            },
            "full_charge": {
                "type": "integer",
                "description": action_param_descriptions["full_charge"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "full_charge"]
    }
},
{
    "name": "get_subscription_status",
    "description": get_action_full_description(action_descriptions, action_returns, "get_subscription_status"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": "string",
                "description": action_param_descriptions["real_name"]
            },
            "account_id": {
                "type": "string",
                "description": action_param_descriptions["account_id"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id"]
    }
},
{
    "name": "pay_subscription",
    "description": get_action_full_description(action_descriptions, action_returns, "pay_subscription"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": "string",
                "description": action_param_descriptions["real_name"]
            },
            "account_id": {
                "type": "string",
                "description": action_param_descriptions["account_id"]
            },
            "payment_method": {
                "type": ["string", "null"],
                "description": action_param_descriptions["payment_method"] + " Set this to null when it is not provided or not applicable."
            },
            "use_credit": {
                "type": ["integer", "null"],
                "description": action_param_descriptions["use_credit"] + " Set this to null when it is not provided or not applicable."
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "payment_method", "use_credit"]
    }
},
{
    "name": "extend_subscription",
    "description": get_action_full_description(action_descriptions, action_returns, "extend_subscription"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": ["string", "null"],
                "description": action_param_descriptions["real_name"] + " Provide this if account_id is not provided; otherwise set to null."
            },
            "account_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["account_id"] + " Provide this if real_name is not provided; otherwise set to null."
            },
            "target_real_name": {
                "type": ["string", "null"],
                "description": action_param_descriptions["target_real_name"] + " Provide this if target_account_id is not provided; otherwise set to null."
            },
            "target_account_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["target_account_id"] + " Provide this if target_real_name is not provided; otherwise set to null."
            },
            "reason": {
                "type": "string",
                "description": action_param_descriptions["reason"]
            },
            "plan_tier": {
                "type": "string",
                "description": action_param_descriptions["plan_tier"]
            },
            "billing_frequency": {
                "type": "string",
                "description": action_param_descriptions["billing_frequency"]
            },
            "duration_cycles": {
                "type": "integer",
                "description": action_param_descriptions["duration_cycles"]
            },
            "discount_percent": {
                "type": "integer",
                "description": action_param_descriptions["discount_percent"]
            },
            "payment_method": {
                "type": ["string", "null"],
                "description": action_param_descriptions["payment_method"] + " Set this to null when it is not provided or not applicable."
            },
            "use_credit": {
                "type": ["integer", "null"],
                "description": action_param_descriptions["use_credit"] + " Set this to null when it is not provided or not applicable."
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "target_real_name", "target_account_id", "reason", "plan_tier", "billing_frequency", "duration_cycles", "discount_percent", "payment_method", "use_credit"]
    }
},
{
    "name": "switch_subscription_billing_frequency",
    "description": get_action_full_description(action_descriptions, action_returns, "switch_subscription_billing_frequency"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": "string",
                "description": action_param_descriptions["real_name"]
            },
            "account_id": {
                "type": "string",
                "description": action_param_descriptions["account_id"]
            },
            "billing_frequency": {
                "type": "string",
                "description": action_param_descriptions["billing_frequency"]
            },
            "reason": {
                "type": "string",
                "description": action_param_descriptions["reason"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "billing_frequency", "reason"]
    }
},
{
    "name": "change_membership_level",
    "description": get_action_full_description(
        action_descriptions, action_returns, "change_membership_level"
    ),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": ["string", "null"],
                "description": action_param_descriptions["real_name"] + " Provide this if account_id is not provided; otherwise set to null."
            },
            "account_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["account_id"] + " Provide this if real_name is not provided; otherwise set to null."
            },
            "reason": {
                "type": "string",
                "description": action_param_descriptions["reason"]
            },
            "target_member_level": {
                "type": "string",
                "description": action_param_descriptions["target_member_level"]
            },
            "payment_method": {
                "type": ["string", "null"],
                "description": action_param_descriptions["payment_method"] + " Set this to null when it is not provided or not applicable."
            },
            "use_credit": {
                "type": ["integer", "null"],
                "description": action_param_descriptions["use_credit"] + " Set this to null when it is not provided or not applicable."
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id", "reason", "target_member_level", "payment_method", "use_credit"]
    }
},
{
    "name": "internal_get_valid_payment_methods",
    "description": get_action_full_description(action_descriptions, action_returns, "internal_get_valid_payment_methods"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
        },
        "additionalProperties": False,
        "required": []
    }
},
{
    "name": "internal_get_valid_refund_methods",
    "description": get_action_full_description(action_descriptions, action_returns, "internal_get_valid_refund_methods"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
        },
        "additionalProperties": False,
        "required": []
    }
},
{
    "name": "internal_get_valid_return_methods",
    "description": get_action_full_description(action_descriptions, action_returns, "internal_get_valid_return_methods"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
        },
        "additionalProperties": False,
        "required": []
    }
},
{
    "name": "internal_get_account_logs",
    "description": get_action_full_description(action_descriptions, action_returns, "internal_get_account_logs"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": ["string", "null"],
                "description": action_param_descriptions["real_name"] + " Provide this if account_id is not provided; otherwise set to null."
            },
            "account_id": {
                "type": ["string", "null"],
                "description": action_param_descriptions["account_id"] + " Provide this if real_name is not provided; otherwise set to null."
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id"]
    }
},
{
    "name": "internal_get_user_credit",
    "description": get_action_full_description(action_descriptions, action_returns, "internal_get_user_credit"),
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {
            "real_name": {
                "type": "string",
                "description": action_param_descriptions["real_name"]
            },
            "account_id": {
                "type": "string",
                "description": action_param_descriptions["account_id"]
            }
        },
        "additionalProperties": False,
        "required": ["real_name", "account_id"]
    }
},
{
    "name": "internal_get_product_catalog",
    "description": get_action_full_description(action_descriptions, action_returns, "internal_get_product_catalog"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
        },
        "additionalProperties": False,
        "required": []
    }
},
{
    "name": "internal_get_purchased_products",
    "description": get_action_full_description(action_descriptions, action_returns, "internal_get_purchased_products"),
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": action_param_descriptions["order_id"]
            }
        },
        "additionalProperties": False,
        "required": ["order_id"]
    }
},
{
    "name": "internal_get_refund_status",
    "description": get_action_full_description(action_descriptions, action_returns, "internal_get_refund_status"),
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": action_param_descriptions["order_id"]
            }
        },
        "additionalProperties": False,
        "required": ["order_id"]
    }
},
{
    "name": "internal_get_order_details",
    "description": get_action_full_description(action_descriptions, action_returns, "internal_get_order_details"),
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": action_param_descriptions["order_id"]
            }
        },
        "additionalProperties": False,
        "required": ["order_id"]
    }
},
{
    "name": "internal_get_promo_code_info",
    "description": get_action_full_description(action_descriptions, action_returns, "internal_get_promo_code_info"),
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {
            "promo_code": {
                "type": "string",
                "description": action_param_descriptions["promo_code"]
            }
        },
        "additionalProperties": False,
        "required": ["promo_code"]
    }
},
{
    "name": "internal_get_interaction_time",
    "description": get_action_full_description(action_descriptions, action_returns, "internal_get_interaction_time"),
    "strict": False,
    "parameters": {
        "type": "object",
        "properties": {
        },
        "additionalProperties": False,
        "required": []
    }
}
]
